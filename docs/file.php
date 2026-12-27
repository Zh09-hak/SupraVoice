<?php
declare(strict_types=1);

// 1. Entity (Մոդել / Դաշտեր)
final class User
{
    public function __construct(
        public readonly string $email,
        public readonly string $passwordHash,
        public readonly DateTimeImmutable $createdAt,
        public ?int $id = null
    ) {}
}

// 2. Repository Interface (Պայմանագիր բազայի հետ աշխատելու համար)
interface UserRepositoryInterface
{
    public function existsByEmail(string $email): bool;
    public function save(User $user): int; // վերադարձնում է նոր օգտագործողի ID-ն
}

// 3. PDO իրականացում (Տվյալների բազայի շերտ)
final class PdoUserRepository implements UserRepositoryInterface
{
    public function __construct(private readonly PDO $pdo) {}

    public function existsByEmail(string $email): bool
    {
        $stmt = $this->pdo->prepare('SELECT 1 FROM users WHERE email = :email LIMIT 1');
        $stmt->execute(['email' => $email]);
        return (bool) $stmt->fetchColumn();
    }

    public function save(User $user): int
    {
        $stmt = $this->pdo->prepare(
            'INSERT INTO users (email, password_hash, created_at)
             VALUES (:email, :password_hash, :created_at)'
        );
        $stmt->execute([
            'email'         => $user->email,
            'password_hash' => $user->passwordHash,
            'created_at'    => $user->createdAt->format('Y-m-d H:i:s'),
        ]);

        return (int) $this->pdo->lastInsertId();
    }
}

// 4. Բացառություններ (Domain Exceptions)
final class RegistrationException extends RuntimeException {}
final class EmailAlreadyExistsException extends RegistrationException {}

// 5. Use Case / Service (Գրանցման սցենարի հիմնական տրամաբանությունը)
final class RegisterUserService
{
    public function __construct(
        private readonly UserRepositoryInterface $users
    ) {}

    public function register(string $rawEmail, string $plainPassword): User
    {
        $email = mb_strtolower(trim($rawEmail));

        if (!filter_var($email, FILTER_VALIDATE_EMAIL)) {
            throw new RegistrationException('Անվավեր էլ․ փոստի հասցե։');
        }

        if (mb_strlen($plainPassword) < 8) {
            throw new RegistrationException('Գաղտնաբառը պետք է լինի առնվազն 8 նիշ։');
        }

        if ($this->users->existsByEmail($email)) {
            throw new EmailAlreadyExistsException('Այս էլ․ փոստով օգտագործող արդեն գոյություն ունի։');
        }

        $passwordHash = password_hash($plainPassword, PASSWORD_DEFAULT);
        if ($passwordHash === false) {
            throw new RegistrationException('Չհաջողվեց հեշավորել գաղտնաբառը։');
        }

        $user = new User(
            email: $email,
            passwordHash: $passwordHash,
            createdAt: new DateTimeImmutable('now')
        );

        $user->id = $this->users->save($user);

        return $user;
    }
}

// 6. Գործարկման օրինակ (Controller / Script)
$pdo = new PDO('sqlite::memory:', null, null, [
    PDO::ATTR_ERRMODE => PDO::ERRMODE_EXCEPTION,
]);

$pdo->exec(
    'CREATE TABLE users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        email TEXT NOT NULL UNIQUE,
        password_hash TEXT NOT NULL,
        created_at TEXT NOT NULL
    )'
);

$repository = new PdoUserRepository($pdo);
$service    = new RegisterUserService($repository);

try {
    $registeredUser = $service->register('  Student@Example.COM ', 'SecretPass123');
    echo "Գրանցումը հաջողվեց, ID: {$registeredUser->id}, Email: {$registeredUser->email}\n";
} catch (RegistrationException $e) {
    echo "Սխալ՝ " . $e->getMessage() . "\n";
}