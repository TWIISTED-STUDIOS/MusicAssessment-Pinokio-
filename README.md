# Soundmark for Pinokio

A local music analysis studio for Windows x64 and NVIDIA RTX. Built for Pinokio. No manual Python, CUDA toolkit, FFmpeg, terminal commands or API keys are needed.

## Add to Pinokio

1. In Pinokio open **Discover → Download from URL**. Paste the **repository URL** from this page, ending in `.git`. Accept the download. If this repo is private, use the GitHub account that owns it when prompted.
2. Click **Install**. Keep Pinokio open while it prepares its AI tools and environment. The installer downloads the CUDA 12.4 versions of PyTorch and TorchAudio, FFmpeg via imageio-ffmpeg, the Python packages and the default model weights. Large downloads may take several minutes. If interrupted, choose Install again. Completed model files are verified and reused.
3. Click **Start** and **Open Web UI**. The header should show NVIDIA GeForce RTX 3090. Use **Check GPU & dependencies** in the stopped app if it shows CPU mode. A recent NVIDIA Windows driver is required for GPU acceleration.

**Private repository access.** If Pinokio cannot sign in to GitHub, use the green **Code → Download ZIP** button on this private repository while signed in. Extract the single project folder inside Pinokio Home's `api` folder, with `pinokio.js` directly inside the project folder. Restart Pinokio, select Soundmark and click Install. ZIP imports lack Git history, so update them by replacing the source files while keeping the data folder. Keep the repo private unless you choose otherwise.

## First session

- Choose a song of 2 seconds to 15 minutes. Use **Full**, **Whisper Turbo**, two voice groups and four beats per bar for a typical duet. Choose **Quick** for a mix-only pass. Import UTF-8 VTT or SRT to use your own words and times instead of Whisper. Small English is optional and downloads when selected.
- Click a track label to solo it. Click the waveform to seek. Space toggles playback and the arrow keys move by 100 ms, or one second with Shift. Zoom in before dragging cue edges.
- Audition a lyric, adjust times and performer labels, then **Save edits**. Editing timing or text clears stale word and phone positions for that cue. **Align English** runs optional PocketSphinx alignment. Review the results against the sound.
- **Export ZIP** writes the archive locally even when the embedded browser blocks downloads. Stop the app or use its menu and open **Projects & exports**. Each project folder contains its own ZIP. Analysis + WAVs includes the decoded stereo mix and any separated stems. Re-exporting replaces that project's previous ZIP of the same type.
- Keep at least 15 GB free for setup and model downloads, plus space for projects. Four minutes of 48 kHz stereo float mix plus four stems occupy about 460 MB before ZIP export. Back up `data/projects` before removing the Pinokio app. The model cache lives in `data/models`.

## What it produces

Editable timeline, stem waveforms, detected beats and downbeats, chord and key estimates, pitch and energy traces, loudness, arrangement changes, automatic transcription, voice grouping and suggested performance and edit markers. Exports include a director note sheet, master JSON, cue and rhythm CSVs, VTT/SRT, words, available phones, and absolute-time beat and pitch MIDI. Times use seconds from the first decoded sample. The review UI and data stay on the local computer. Only use trusted audio files.

## Limits

- Automatic labels are suggestions. CAMPPlus groups voices by sound and can split one singer by register or merge singers. Quick mode uses spectral and pitch features. A voice group is not a separated singer track. The vocal stem includes backing vocals. There is no reliable automatic simultaneous-singer separation or gender identification.
- Beat This! estimates the beat grid. Choosing regular meter fits the most frequent predicted downbeat phase. Raw downbeats are retained. Chords are major/minor templates. Sections represent acoustic changes, not definitive verse/chorus classifications.
- Whisper can invent or miss lyrics. Long or repetitive spans get a shorter retry. English phone alignment can skip cues, especially singing, unusual spellings and names. Word and phoneme files can be partial or empty. Pitch MIDI is monophonic and can track instruments in Quick mode.
- Install preloads Demucs, Beat This!, CAMPPlus, Whisper Turbo and Base English. The first two run on CPU or GPU, CAMPPlus runs on CPU, and Whisper uses GPU when available. Errors in optional models are reported in the project. Check Pinokio's Terminal for diagnostics.
- Use **Update from GitHub** on a Git install when stopped. It only fast-forwards the source and rechecks the environment. Repair installation preserves project data.

## Tool credits

[Demucs](https://github.com/facebookresearch/demucs), [Beat This!](https://github.com/CPJKU/beat_this), [OpenAI Whisper](https://github.com/openai/whisper), [3D-Speaker CAMPPlus](https://github.com/modelscope/3D-Speaker), [Praat Parselmouth](https://github.com/YannickJadoul/Parselmouth), [PocketSphinx](https://github.com/cmusphinx/pocketsphinx), FFmpeg, PyTorch, ONNX Runtime, SciPy and Mido. Third-party code and model files retain their respective licences. Check model terms for commercial deployment. No song data or model weights are committed.
