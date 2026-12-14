# Soundmark for Pinokio

A local music analysis studio for Windows x64 and NVIDIA RTX. Built for Pinokio. No manual Python, CUDA toolkit, FFmpeg, terminal commands or API keys are needed.

## Add to Pinokio

1. In Pinokio open **Discover → Download from URL**. Paste the **repository URL** from this page, ending in `.git`. Accept the download. If this repo is private, use the GitHub account that owns it when prompted.
2. Click **Install**. Keep Pinokio open while it prepares its AI tools and environment. The installer downloads the CUDA 12.4 versions of PyTorch and TorchAudio, FFmpeg via imageio-ffmpeg, the Python packages and the default model weights. Large downloads may take several minutes. If interrupted, choose Install again. Completed model files are verified and reused.
3. Click **Start** and **Open Web UI**. The header should show NVIDIA GeForce RTX 3090. Use **Check GPU & dependencies** in the stopped app if it shows CPU mode. A recent NVIDIA Windows driver is required for GPU acceleration.

**Private repository access.** If Pinokio cannot sign in to GitHub, use the green **Code → Download ZIP** button on this private repository while signed in. Extract the single project folder inside Pinokio Home's `api` folder, with `pinokio.js` directly inside the project folder. Restart Pinokio, select Soundmark and click Install. ZIP imports lack Git history, so update them by replacing the source files while keeping the data folder. Keep the repo private unless you choose otherwise.

## Update an existing project

Stop Soundmark in Pinokio and choose **Update from GitHub**. Start it again, open your project and select **Repair English**. This reuses saved audio and stems. The update adds about 820 MiB of verified model downloads. You can run repair offline after installation.

- Full projects use vocal levels to flag uncovered passages and inspect words that span long quiet breaks. Automatic transcripts get a second pass on gaps of at least two seconds using Small English and Base English on both the mix and vocals. Wav2Vec2 compares the spellings against an independent English decode. Agreement is a text similarity heuristic. Alternates and recovered lines need listening checks.
- Check the review list and click a time to listen. The detector can miss quiet vocals and flag reverb, held notes or bleed. The app leaves short gaps for review. English alignment retries at different speeds and keeps complete results. A missing phone list means alignment was unavailable. Visemes are approximate mouth shape labels derived from phonemes.
- **Import reviewed ZIP or timed lyrics** accepts VTT, SRT or a matching reviewed analysis archive containing VOCALIST_TIMELINE, WORD_TIMESTAMPS, PHONEME_TIMESTAMPS, CHORD_MAP and MUSICAL_STRUCTURE JSON files. The app checks the original file hash in logs/hashes.log for new projects or compares BEAT_MAP and duration on older projects. A normal Soundmark export is a separate format. Use a trusted archive. Reviewed report labels and timing stay protected during alignment.
- **Undo last pass** swaps the current project with the previous snapshot. Export valuable edits first. Each new repair, alignment or import replaces that snapshot. Edits saved in this version protect manual lyrics from automatic gap filling. Older projects have no per-edit history, so check the result before doing another pass.
- New exports include Review.csv, Quality.json, Sections.json, Visemes.json and Alternatives.json. Re-export after making changes.

## First session

- Choose a song of 2 seconds to 15 minutes. Use **Full**, **Whisper Turbo**, two voice groups and four beats per bar for a typical duet. Choose **Quick** for a mix-only pass. Import UTF-8 VTT or SRT to use your own words and times instead of Whisper. Large v3 downloads on first use. Disable English verification for other languages.
- Click a track label to solo it. Click the waveform to seek. Space toggles playback and the arrow keys move by 100 ms, or one second with Shift. Zoom in before dragging cue edges.
- Audition a lyric, adjust times and performer labels, then **Save edits**. Editing timing or text clears stale word and phone positions for that cue. **Align English** reruns PocketSphinx alignment. Review the results against the sound.
- **Export ZIP** writes the archive locally even when the embedded browser blocks downloads. Stop the app or use its menu and open **Projects & exports**. Each project folder contains its own ZIP. Analysis + WAVs includes the decoded stereo mix and any separated stems. Re-exporting replaces that project's previous ZIP of the same type.
- Keep at least 15 GB free for setup and model downloads, plus space for projects. Four minutes of 48 kHz stereo float mix plus four stems occupy about 460 MB before ZIP export. Back up `data/projects` before removing the Pinokio app. The model cache lives in `data/models`.

## What it produces

Editable timeline, stem waveforms, detected beats and downbeats, chord and key estimates, pitch and energy traces, loudness, arrangement changes, automatic transcription, voice grouping and suggested performance and edit markers. Exports include a director note sheet, master JSON, cue and rhythm CSVs, VTT/SRT, words, available phones, and absolute-time beat and pitch MIDI. Times use seconds from the first decoded sample. The review UI and data stay on the local computer. Only use trusted audio files.

## Limits

- Automatic labels are suggestions. CAMPPlus groups voices by sound and can split one singer by register or merge singers. Quick mode uses spectral and pitch features. A voice group is not a separated singer track. The vocal stem includes backing vocals. There is no reliable automatic simultaneous-singer separation or gender identification.
- Beat This! estimates the beat grid. Choosing regular meter fits the most frequent predicted downbeat phase. Raw downbeats are retained. Chords use major/minor templates with a key preference. Sections represent acoustic changes, not definitive verse/chorus classifications.
- Whisper can invent or miss lyrics. Long or repetitive spans get a shorter retry. English phone alignment can skip cues, especially singing, unusual spellings and names. Word and phoneme files can be partial or empty. Pitch MIDI is monophonic and can track instruments in Quick mode.
- Install preloads Demucs, Beat This!, CAMPPlus, Whisper Turbo, Small English, Base English and Wav2Vec2 ASR Base 960H. The first two run on CPU or GPU, CAMPPlus runs on CPU, and Whisper uses GPU when available. Errors in optional models are reported in the project. Check Pinokio's Terminal for diagnostics.
- Use **Update from GitHub** on a Git install when stopped. It only fast-forwards the source and rechecks the environment. Repair installation preserves project data.

## Tool credits

[Demucs](https://github.com/facebookresearch/demucs), [Beat This!](https://github.com/CPJKU/beat_this), [OpenAI Whisper](https://github.com/openai/whisper), [3D-Speaker CAMPPlus](https://github.com/modelscope/3D-Speaker), [Praat Parselmouth](https://github.com/YannickJadoul/Parselmouth), [PocketSphinx](https://github.com/cmusphinx/pocketsphinx), FFmpeg, PyTorch, ONNX Runtime, SciPy and Mido. Third-party code and model files retain their respective licences. Check model terms for commercial deployment. No song data or model weights are committed.
