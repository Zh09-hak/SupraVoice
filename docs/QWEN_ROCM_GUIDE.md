# ROCm для F5-TTS на RX 6900 XT (Windows) — инструкция владельцу

Составлено Qwen 28.12.2026. Агент это НЕ выполняет: установка новая, окружение новое, всё делает владелец.
Существующее окружение `f5` (CPU) не трогать — оно остаётся запасным.

## Что выбрано и почему
Полуфициальные nightly-колёса AMD TheRock под `gfx103X-dgpu` (RX 6800/6900, наш gfx1030):
PyTorch 2.10.0 + ROCm 7.12.0a20260204, **torchaudio той же версии есть** — он нужен F5-TTS
(ресемплер и MelSpectrogram). Источник подхода: пациентx, ComfyUI-Zluda issue #431 (февраль 2026),
ссылки проверены живыми 28.12.2026 (HTTP 200).

Альтернатива: форк `lgcyaxi/pytorch-rocm-rx6900xt-windows` (релиз 22.12.2026, ROCm 7.13, torch 2.17 alpha) —
новее и точнее под нашу карту, но **без torchaudio**, для F5-TTS это риск. Брать, если первый путь не заведётся.

## Требования
- Свежий драйвер AMD Adrenalin (если давно не обновлял — обнови перед установкой).
- Python 3.12 (колёса только cp312). В новом conda-окружении ниже он поставится сам.
- ~3 ГБ места под колёса (SDK ~830 МБ + torch и библиотеки).
- Не задавать переменные HIP_PATH / ROCM_PATH — колёса несут библиотеки сами.

## Шаги (Anaconda PowerShell Prompt)
```powershell
conda create -n f5-rocm python=3.12 -y
conda activate f5-rocm
python -m pip install --upgrade pip

# ROCm SDK (nightly staging, gfx1030)
pip install https://rocm.nightlies.amd.com/v2-staging/gfx103X-dgpu/rocm-7.12.0a20260204.tar.gz https://rocm.nightlies.amd.com/v2-staging/gfx103X-dgpu/rocm_sdk_core-7.12.0a20260204-py3-none-win_amd64.whl https://rocm.nightlies.amd.com/v2-staging/gfx103X-dgpu/rocm_sdk_devel-7.12.0a20260204-py3-none-win_amd64.whl https://rocm.nightlies.amd.com/v2-staging/gfx103X-dgpu/rocm_sdk_libraries_gfx103x_dgpu-7.12.0a20260204-py3-none-win_amd64.whl

# PyTorch + torchaudio + torchvision (одна сборка ROCm)
pip install https://rocm.nightlies.amd.com/v2-staging/gfx103X-dgpu/torch-2.10.0%2Brocm7.12.0a20260204-cp312-cp312-win_amd64.whl https://rocm.nightlies.amd.com/v2-staging/gfx103X-dgpu/torchaudio-2.10.0%2Brocm7.12.0a20260204-cp312-cp312-win_amd64.whl https://rocm.nightlies.amd.com/v2-staging/gfx103X-dgpu/torchvision-0.25.0%2Brocm7.12.0a20260204-cp312-cp312-win_amd64.whl

# F5-TTS и обвязка
pip install f5-tts huggingface_hub soundfile sherpa-onnx scipy
```
В PowerShell `%2B` писать как есть (одинарный процент). В .bat-файле удваивать: `%%2B`.

## Проверка
```powershell
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
Ожидается `True` и имя RX 6900 XT. ROCm в PyTorch называется `cuda` — это нормально.

Пробная генерация 3 реплик на GPU (из корня репозитория):
```powershell
cd C:\SupraVoice_Benchmark
python scripts\supravoice_tts_f5.py --variant F5TTS_v1_Base_accent_tune --name scene3_f5_rocm_test --eval-dir results\scene3_dub --device cuda --limit 3
```
Сравни время на реплику с CPU (~100 с) и послушай. Если качество то же и быстрее — скажи агенту,
он остановит CPU-прогон и продолжит на GPU (готовые файлы пропускаются, перегенерация не нужна).

## Если не завелось
- `HIP error: device kernel image is invalid` — сборка не под ту архитектуру; наша gfx1030 поддерживается,
  проверить `torch.cuda.get_device_capability()` и что не подмешался другой torch.
- Nightly-ссылки могут протухнуть — свежие искать в `https://rocm.nightlies.amd.com/v2-staging/gfx103X-dgpu/`
  или взять форк lgcyaxi (тогда torchaudio придётся подбирать отдельно, см. выше).
- Ничего не менять в готовых окружениях и драйверах без отдельного решения; откат — просто удалить
  окружение f5-rocm (с разрешения владельца) и остаться на CPU.
