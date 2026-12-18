# Manual speaker review

Automatic clustering can split one real character into multiple groups. Do not assume a generated group ID is a character identity. Listen to representative clips, then enroll only groups whose identity has been manually confirmed.

## 1. Generate review clips

Run a full scene scan first:

\`\`\`powershell
python scripts/supravoice_dub_script.py scan --config project.json --scene game_scene_001
\`\`\`

Then export representative clips using the same project profile:

\`\`\`powershell
python scripts/supravoice_export_speaker_review.py --config project.json --input output/game_scene_001_dub_script.csv
\`\`\`

By default, up to three of the longest, temporally separated turns are exported per group. Clips are written as PCM WAV at 48 kHz with a small amount of audio before and after each turn. The configured audio stream, channel policy, and source timeline offset are applied. Generated files are stored below \`work/speaker_review/\` and are ignored by Git.

The output contains:

- \`review.csv\`: one row per group, with editable identity and merge fields;
- \`samples.csv\`: one row per exported clip, with its line ID and source timestamps;
- \`clips/<group>/\`: representative WAV clips for listening;
- \`summary.json\`: a sanitized summary of the export settings and counts.

Fill in \`display_name\`, optionally use \`canonical_speaker_id\` for your notes, and set \`review_status\` to \`reviewed\` after listening. When several model groups are the same character, list the other group IDs in \`merge_with_groups\`. The review CSV is a human worksheet; the CLI enrollment command is the authoritative operation.

## 2. Enroll one group or combine over-split groups

A project speaker catalog must contain the canonical speaker ID and accepted display name/aliases. The name supplied to \`--name\` must resolve uniquely in that catalog.

Single group:

\`\`\`powershell
python scripts/supravoice_dub_script.py enroll --config project.json --scene game_scene_001 --name "speaker_6=Donovan"
\`\`\`

Combine several groups that you have confirmed belong to the same character:

\`\`\`powershell
python scripts/supravoice_dub_script.py enroll --config project.json --scene game_scene_001 --name "speaker_3+speaker_8=Donovan"
\`\`\`

You may provide multiple \`--name\` arguments in one command. Group embeddings are combined using speech-duration weighting, then L2-normalized. The enrollment keeps the combined source group IDs as provenance. A group already included in an enrollment cannot be enrolled again individually or in a second combination for the same scene and asset.

The \`min_group_seconds\` threshold is applied to the combined duration. This allows several short fragments to form a sufficiently long confirmed sample, but do not combine groups unless listening supports the same-speaker decision.

## 3. Re-run the scan using the enrolled registry

After enrollment, run the scan again. The registry will rank groups against approved speaker samples. Automatic name assignment remains disabled unless a calibrated similarity threshold and margin are configured in the project profile.

A review clip export or one successful enrollment does not calibrate those thresholds. Keep uncertain groups unknown and preserve manual-review status.
