# Soundmark for Pinokio

A local music analysis studio for Windows x64 and NVIDIA RTX. Built for Pinokio. No manual Python, CUDA toolkit, FFmpeg, terminal commands or API keys are needed.

## Add to Pinokio

1. In Pinokio open **Discover → Download from URL**. Paste the **repository URL** from this page, ending in `.git`. Accept the download. If this repo is private, use the GitHub account that owns it when prompted.
2. Click **Install**. Keep Pinokio open while it prepares its AI tools and environment. The installer downloads the CUDA 12.4 versions of PyTorch and TorchAudio, FFmpeg via imageio-ffmpeg, the Python packages and the default model weights. Large downloads may take several minutes. If interrupted, choose Install again. Completed model files are verified and reused.
3. Click **Start** and **Open Web UI**. The header should show NVIDIA GeForce RTX 3090. Use **Check GPU & dependencies** in the stopped app if it shows CPU mode. A recent NVIDIA Windows driver is required for GPU acceleration.

**Private repository access.** If Pinokio cannot sign in to GitHub, use the green **Code → Download ZIP** button on this private repository while signed in. Extract the single project folder inside Pinokio Home's `api` folder, with `pinokio.js` directly inside the project folder. Restart Pinokio, select Soundmark and click Install. ZIP imports lack Git history, so update them by replacing the source files while keeping the data folder. Keep the repo private unless you choose otherwise.

## Update an existing project

Stop Soundmark in Pinokio and choose **Update from GitHub**. Start it again, open your project and select **Align English** to fill missing timings while keeping your lyrics, audio and stems. Use **Repair English** for transcript review on automatic projects.

## Version 6.4 precision timing repair

For a saved project with timed lyrics and isolated vocals, run **Check lip sync** once after updating. No transcription or new upload is needed. The scan leaves the project timings unchanged.

**Apply strong matches** moves eligible boundaries by up to 150 ms when two local fits agree within 30 ms and the vocal spectrum changes more clearly at the proposed time. **Review timing suggestions** lets you audition saved and proposed clips and apply only ticked changes. Shared edges require agreement from both words. Cue limits, reviewed lines and hand-edited timing are protected. Some warnings have no safe proposal.

Each pass retimes affected phonemes, checks for overlaps and updates the scores using the same fits. The scores measure consistency. Listen to confirm real sync. **Undo last pass** restores the previous snapshot until another edit replaces it. Export immediately after a pass for PrecisionRepair.json and the updated Visemes.json.

## Version 6.3 lip sync review

Open a saved project with aligned English words, including projects with approved repeats. Select **Check lip sync**. This optional CPU check uses local stems or the mix. It keeps existing timings, voice assignments and the Undo snapshot. A new song still uses the fast import workflow until you request this extra check.

**Listen and adjust timing** opens the priority list. Listen to the line, word or individual phoneme at 1×, 0.75× or 0.5×. Check the source label above the list. The 10 ms energy display highlights the selected sound. Select Start or End, click the display or enter seconds, then use Preview and Save boundary. Shared edges move together, including between touching words. Existing cue limits and neighbouring sounds constrain the edit. Adjust by at most 500 ms per save. Each save replaces the last Undo snapshot. Reviewed report timings stay protected.

The check compares the saved timeline with two PocketSphinx fits using different context and speed. Difficult lines fall back to smaller groups using the existing word ranges for context. The fits share a model and can share mistakes. Listen before changing timings. Scores are review aids and cannot establish accuracy without a human-timed reference.

- **Lyric agreement** averages the available character similarity readings against the acoustic transcript. It excludes the previous timing and coverage penalties.
- **Timing stability** shows the percentage of words with two matching word fits whose edges are stable. The usual tolerance is 85 ms. Rapid lines and short words use 50 ms. Sustained voiced vowels allow 145 ms at the end. An early or late flag needs both estimates beyond tolerance in the same direction and limited disagreement. Positive offsets mean the alternative fits place that edge later. Never apply a displayed offset blindly.
- **Lip-sync readiness** shows the share of all lyric words that pass the strict checks, including phonemes, consistent fits and signal support. Unverified words do not pass. This score can be low even when playback sounds right.
- **Phoneme support** measures boundary consistency for identical pronunciations. Vowels also use vocal energy and pitched frames. Quiet consonants can be correct. Blank scores indicate missing evidence.
- **Voice checks** compare clips with other longer, confident examples from each group, excluding the current line. Potential simultaneous pitches are kept out of the speaker examples. These checks suggest listening points and leave assignments unchanged.

The export adds LipSync.json, WordChecks.csv, PhoneChecks.csv, VoiceChecks.csv and VocalLayers.csv. The local sync-fits.json cache lets a boundary edit refresh the scores without rerunning both fits. If the cache is unavailable, rerun Check lip sync. Editing the vocal timeline or realigning can clear stale results.

## Version 6.2 vocal review

Use **Direct alignment · skip Whisper** with a full English TXT and four stems. For a saved, unedited V6.1 Direct TXT project, use **Recheck direct TXT**. It reuses saved audio and rebuilds vocal timings and speaker groups. Export valuable edits first. **Undo last pass** keeps one previous snapshot. A new pass replaces that snapshot.

- Soundmark skips leading metadata fields and a likely title matching the audio filename, including long truncated names. The project shows skipped lines. Select **Keep title and metadata as sung words** on upload if the header belongs in the performance.
- In **Direct TXT review**, play both parts of any proposed repeat. Tick **Split into two** for confirmed repetitions and choose **Apply selected repeats & align**. The app replaces the selected phrase with two timed copies. Other detected sounds remain listening suggestions. Held notes, reverb or stem leakage can resemble humming, ad-libs or backing vocals. Backing detection looks for simultaneous pitches and cannot identify individual singers.
- Speaker grouping uses several initialisations and favours longer examples when enough are available. Check the resulting labels by ear. Selective checks rescore up to 16 low-agreement lines at nearby offsets using existing Wav2Vec2 output. They never move lines automatically.
- **Alignment confidence** is an uncalibrated review score. Each scored line uses character agreement with the speech model times its timed-word fraction, reduced by a quarter if the nearby audio check favours a shift. The displayed average weights each scored line equally. A low score can reflect pronunciation or singing style. It does not measure the percentage of correct words or exact lip sync.
- Performance.json records elapsed processing time for the new analysis or direct recheck. On CUDA it includes peak PyTorch allocated memory. When available, nvidia-smi samples device-wide utilisation every three seconds, including other applications. A later split or ZIP export does not change that recorded duration.
- The ZIP includes AlignmentConfidence.csv and, for direct checks, VocalEvents.csv, VocalEvents.json and AudioChecks.csv. ReferenceLyrics.txt reflects the direct timeline after approved splits. Use the transcript comparison mode below for independent Whisper text.

## Version 6.1 speed options

- With finished English lyrics, select **New track**, add the recording and TXT, and use **Direct alignment · skip Whisper**. Soundmark follows the supplied words in order through the audio using Wav2Vec2, then estimates phonemes and voice groups. Full mode still separates all four stems. The original lyric lines are in ReferenceLyrics.txt. This path skips transcription and its comparison and undo snapshot. Incorrect lyrics, missing repeats or an unrelated sheet can still produce plausible timestamps. Listen before relying on the results.
- To compare two readings, choose **Compare with Whisper**. The workflow below applies to that mode. Full mix and vocal cross-checks are optional and take extra time.
- Without a TXT, Whisper Turbo is the GPU default. English verification with cross-checks off leaves primary word timing to Wav2Vec2 and PocketSphinx. Other workflows, including gap recovery, can still use Whisper word timestamps. A Triton fallback warning indicates slower timing routines and does not establish that the whole run switched to CPU.
- The progress screen reports elapsed time and time since the last processing update. Decoder steps are model calls within a pass. They can restart on retries. Wav2Vec2 reports audio blocks. Neither is a percentage of the whole job.

## Reference lyrics with Whisper

1. Choose **New track**, add the recording, then select a UTF-8 plain text file under **Reference lyrics**. For English songs, use one phrase per line in performance order. Write every chorus in full. Standalone headings such as `[Verse]` are skipped. Spell out numbers. SRT and VTT still use the supplied timestamps.
2. Select **Compare with Whisper** for TXT, then **Analyse track**. Soundmark transcribes first, saves the automatic pass and then aligns the reference to the same audio. Unchanged phrases can retain existing word and phoneme times. **Undo last pass** switches back until another pass replaces that snapshot.
3. Open the differences in **Reference lyrics** and play any row. The comparison uses the transcript just before the reference was applied. It stays fixed after edits. Text similarity counts twice the number of ordered matching words divided by the combined word count, ignoring case and punctuation. It measures agreement between texts. Word timing and phoneme coverage measure how much of the current timeline has data. Neither score establishes singing accuracy or lip sync.
4. If the texts are too different or a line cannot be located, the automatic project stays available. Check for missing repeats or incorrect line breaks, then use **Import reviewed ZIP or lyrics** to try the TXT again. Check performer labels and passages where only one version has words.

The analysis ZIP includes ReferenceLyrics.txt, ReferenceComparison.json and LyricDifferences.csv after a successful TXT import or paste. The TXT contains the lyric lines used for matching.

## Version 5 English timing

- The update downloads and verifies a small pronunciation model from the [g2p_en 2.1.0 distribution](https://pypi.org/project/g2p-en/2.1.0/) by Kyubyong Park and Jongseok Kim ([Apache 2.0](https://github.com/Kyubyong/g2p)). Soundmark reads the numeric checkpoint locally. After installation you can align offline.
- Alignment retries edited lines and short words using surrounding audio. Export checks timing ranges and reports missing words in MissingTiming.csv and estimated pronunciations in Pronunciations.csv. The count includes lyrics without any word records. Complete coverage means every word has timing and phoneme data. Listen to check the words and synchronisation.
- For a known script, first align the existing transcript. Open **Paste lyrics without timestamps**, include all repeats in performance order, then click **Match lyrics to audio**. Exact matches can reuse existing phoneme timings. Check names, line boundaries and changes in speaker before exporting.

## Repair and review

- Full projects use vocal levels to flag uncovered passages and inspect words that span long quiet breaks. Automatic transcripts get a second pass on gaps of at least two seconds using Small English and Base English on both the mix and vocals. Wav2Vec2 compares the spellings against an independent English decode. Agreement is a text similarity heuristic. Alternates and recovered lines need listening checks.
- Check the review list and click a time to listen. The detector can miss quiet vocals and flag reverb, held notes or bleed. The app leaves short gaps for review. English alignment retries at different speeds and keeps individual successful words. A missing phone list means alignment was unavailable. Visemes are approximate mouth shape labels derived from phonemes.
- **Import reviewed ZIP or lyrics** accepts TXT, VTT, SRT or a matching reviewed analysis archive containing VOCALIST_TIMELINE, WORD_TIMESTAMPS, PHONEME_TIMESTAMPS, CHORD_MAP and MUSICAL_STRUCTURE JSON files. The app checks the original file hash in logs/hashes.log for new projects or compares BEAT_MAP and duration on older projects. A normal Soundmark export is a separate format. Use a trusted archive. Reviewed report labels and timing stay protected during alignment.
- **Undo last pass** swaps the current project with the previous snapshot. Export valuable edits first. Each new repair, alignment or import replaces that snapshot. Edits saved in this version protect manual lyrics from automatic gap filling. Older projects have no per-edit history, so check the result before doing another pass.
- New exports include Review.csv, Quality.json, Sections.json, Visemes.json and Alternatives.json. Re-export after making changes.

## Version 4 lyric review

For an existing automatic project, choose **Repair English**. For a new song, use **Full**, English verification and **Cross-check lyrics on mix and vocals**. The extra passes can take several minutes. The app stores their word lists in the local project folder and reuses them. On a previously checked project, another repair can retry missing phones without running the same lyric votes again.

**Lyric review** shows the current line in bold, its alternative below and the evidence used. Listen with the time button. Tick any suggestions you want to use or applied changes you want to restore, then click **Apply selected & align**. **Select hook suggestions** ticks every pending repeated-hook reading. Check those selections before applying. User choices count as manual edits and protect the project from automatic rewriting. **Undo last pass** restores one previous snapshot.

Whisper Base English reads the mix and Small English reads the vocal stem. The app compares their timing with the primary transcript and recurring passages. A single-word change requires multiple supporting sources, a nearby model reading and a strong Wav2Vec2 acoustic score to apply automatically. These models can share mistakes. A disagreement between the audio score and repeated lines stays a suggestion. Short doubled phrases can also produce dictionary suggestions. They always require selection. The app retries missing phonemes on isolated word audio, keeping previously successful neighbouring words.

**Paste lyrics without timestamps** or import a UTF-8 TXT file on a project with a transcript. Include the full song with every repetition in order. Use one line per phrase. The app matches existing words, estimates boundaries and realigns the supplied text. It rejects a poor overall match. Check lines with few word matches, overlapping voices and instrumental breaks. Use timed captions if the lyric sheet differs substantially. Paste or TXT replaces the existing vocal timeline. Export your work before a new pass if you need more than one backup.

Analysis exports include LyricReview.csv and LyricReview.json. The original and alternate lines, time ranges, evidence and selection state stay together. The acoustic score difference is a relative comparison within a cue and is not a probability.

## Timing and review

Use **Repair English** on a full automatic project for the entire pass. **Align English** retries phoneme alignment within the current cue boundaries. Reviewed reports stay protected. Wav2Vec2 locates English words against the audio, then PocketSphinx tries whole lines, smaller groups and individual words. Silence filtering requires both very low separated vocal energy and an empty independent decode. Check **Excluded during silence** to audition removed cues.

- The header counts words with phoneme data and completely aligned cues separately. A high count alone cannot verify a lyric or lip-sync. Compare the results with the vocal stem.
- **Compare repeated lines** highlights conflicting words in repeated contexts. Use the two playback buttons before editing. Repeated mistakes are possible. The comparison never replaces text automatically.
- Recurring phrases can suggest chorus or refrain spans across different line breaks. Section names are estimates, and one chorus can contain several acoustic sections. The original acoustic label is kept on inferred sections.
- Fresh English projects order voice groups by their first sustained appearance. Repairs retain existing group names where possible. Letters are local to the project and do not establish singer identity.
- Exports include RepeatedLines.json and ExcludedCues.json. All timing uses seconds from the start of decoded audio.

## First session

- Choose a song of 2 seconds to 15 minutes. Use **Full**, **Whisper Turbo** for automatic transcription, two voice groups and four beats per bar for a typical duet. Choose **Quick** for a mix-only pass. Import UTF-8 VTT or SRT to use your own words and times instead of Whisper. Large v3 downloads on first use. Disable English verification for other languages.
- Click a track label to solo it. Click the waveform to seek. Space toggles playback and the arrow keys move by 100 ms, or one second with Shift. Zoom in before dragging cue edges.
- Audition a lyric, adjust times and performer labels, then **Save edits**. Editing timing or text clears stale word and phone positions for that cue. **Align English** reruns PocketSphinx alignment. Review the results against the sound.
- **Export ZIP** writes the archive locally even when the embedded browser blocks downloads. Stop the app or use its menu and open **Projects & exports**. Each project folder contains its own ZIP. Analysis + WAVs includes the decoded stereo mix and any separated stems. Re-exporting replaces that project's previous ZIP of the same type.
- Keep at least 15 GB free for setup and model downloads, plus space for projects. Four minutes of 48 kHz stereo float mix plus four stems occupy about 460 MB before ZIP export. Back up `data/projects` before removing the Pinokio app. The model cache lives in `data/models`.

## What it produces

Editable timeline, stem waveforms, detected beats and downbeats, chord and key estimates, pitch and energy traces, loudness, arrangement changes, automatic transcription, voice grouping and suggested performance and edit markers. Exports include a director note sheet, master JSON, cue and rhythm CSVs, VTT/SRT, words, available phones, and absolute-time beat and pitch MIDI. Times use seconds from the first decoded sample. The review UI and data stay on the local computer. Only use trusted audio files.

## Limits

- Automatic labels are suggestions. CAMPPlus groups voices by sound and can split one singer by register or merge singers. Quick mode uses spectral and pitch features. A voice group is not a separated singer track. The vocal stem includes backing vocals. There is no reliable automatic simultaneous-singer separation or gender identification.
- Beat This! estimates the beat grid. Choosing regular meter fits the most frequent predicted downbeat phase. Raw downbeats are retained. Chords use major/minor templates with a key preference. Section labels depend on acoustic changes and repeated lyrics.
- Whisper can invent or miss lyrics. Long or repetitive spans get a shorter retry. English phone alignment can skip cues, especially singing, unusual spellings and names. Word and phoneme files can be partial or empty. Pitch MIDI is monophonic and can track instruments in Quick mode.
- Install preloads Demucs, Beat This!, CAMPPlus, Whisper Turbo, Small English, Base English and Wav2Vec2 ASR Base 960H. The first two run on CPU or GPU, CAMPPlus runs on CPU, and Whisper uses GPU when available. Errors in optional models are reported in the project. Check Pinokio's Terminal for diagnostics.
- Use **Update from GitHub** on a Git install when stopped. It only fast-forwards the source and rechecks the environment. Repair installation preserves project data.

## Tool credits

[Demucs](https://github.com/facebookresearch/demucs), [Beat This!](https://github.com/CPJKU/beat_this), [OpenAI Whisper](https://github.com/openai/whisper), [3D-Speaker CAMPPlus](https://github.com/modelscope/3D-Speaker), [Praat Parselmouth](https://github.com/YannickJadoul/Parselmouth), [PocketSphinx](https://github.com/cmusphinx/pocketsphinx), FFmpeg, PyTorch, ONNX Runtime, SciPy and Mido. Third-party code and model files retain their respective licences. Check model terms for commercial deployment. No song data or model weights are committed.
