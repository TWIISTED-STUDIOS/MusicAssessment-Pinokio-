<p align="center">
  <img src="docs/images/soundmark.svg" width="340" alt="Soundmark">
</p>

<h3 align="center">Turn a song into an editable timeline for music video production.</h3>

<p align="center">Separate the instruments, find the beat and time the lyrics on your own PC.</p>

<p align="center">
  <a href="#install-in-pinokio"><strong>Install in Pinokio</strong></a> &nbsp; · &nbsp;
  <a href="#your-first-track">First track</a> &nbsp; · &nbsp;
  <a href="#check-lip-sync">Lip sync</a> &nbsp; · &nbsp;
  <a href="#export-your-project">Exports</a>
</p>

![Soundmark timeline with chord changes, a beat grid, five waveforms and editable vocal cues](docs/images/timeline.png)

Soundmark is a local music analysis app for **Pinokio on Windows**. Drop in a finished song and explore the mix, vocals, drums, bass and remaining instruments on the same timeline. Loop a phrase, adjust the lyric boundaries and export timing data for your editor or animation tools.

- **Plan cuts.** Find downbeats, section changes and rises in energy. Add your own section names and visual directions.
- **Build captions.** Bring plain English lyrics, import timed subtitles or transcribe from the recording.
- **Prepare mouth animation.** Inspect individual speech sounds and export their timings with suggested mouth shapes.
- **Work locally.** Audio processing runs on your machine. Installation and model downloads need internet access. No API key is required.

## Install in Pinokio

Designed for Windows x64 and an NVIDIA RTX GPU with a current driver. CPU processing is available and can be considerably slower. Allow several GB for models and additional space for each project's uncompressed audio.

1. Open [Pinokio](https://pinokio.co/) and choose **Discover → Download from URL**.
2. Paste the repository address below and confirm the download.

   ```text
   https://github.com/TWIISTED-STUDIOS/MusicAssessment-Pinokio-.git
   ```

3. Click **Install**. Pinokio prepares Python, PyTorch, FFmpeg and the default models. Keep it open until installation finishes.
4. Click **Start → Open Web UI**. Check the device shown in the top bar.

<details>
<summary>Updating, GPU checks and private repository access</summary>

Stop Soundmark in Pinokio to see **Update from GitHub**, **Check GPU & dependencies** and **Repair installation**. Update keeps your projects in the local `data` folder. Back up that folder before moving or removing the app.

If GitHub requests authentication, use an account with access to the repository. A ZIP installation has no Git history and cannot pull updates. If the app falls back to CPU, update your NVIDIA driver and run the GPU check.

</details>

## Your first track

![New analysis screen showing audio upload, stem selection and optional reference lyrics](docs/images/studio.png)

1. Select **New track** and drop in a WAV, MP3, FLAC or M4A file up to 15 minutes long.
2. Choose **Full · four stems** for vocal isolation and neural timing checks. **Quick** analyses the mix alone.
3. If you have the lyrics, add a UTF-8 TXT file with one sung phrase per line. Include every repeat in performance order. Use SRT or VTT if you already have timestamps.
4. Choose **Analyse track**. Once the timeline opens, select a stem, zoom into a section and loop a cue to check it by ear.
5. Drag cue edges or edit times in seconds, then choose **Save edits**.

### Find the moments that matter

Use **Pitch & energy** to see where a melody climbs, a drop begins or the supporting instruments fall away. Click the plot to listen from that point. Use **Sections** and **Director markers** to plan the edit.

![Pitch trace and colour-coded energy curves for the mix and separated instruments](docs/images/pitch.png)

## Check lip sync

Open a full project with aligned English lyrics. **Check lip sync** runs two local phonetic fits. **Compare neural timing** adds Wav2Vec2 word alignment, Charsiu phoneme analysis and a singing model that listens to the vocals and full mix. Both checks keep the saved timings intact.

| What you see | What it means |
| --- | --- |
| Timing coverage | How many lyric words have usable timing data |
| Strict checks passed | How many words passed every original diagnostic |
| Neural timing | How often Wav2Vec2 and the singing model both place each word's start and end within 100 ms of the saved times |
| Clip boundary | A fit reached the edge of its audio window. The offset may be misleading. |

Open **Listen and adjust timing** to compare word previews. A held note, overlapping voices or a repeated hook can confuse several models at once. Use **Review timing suggestions** to audition changes before applying them. **Undo last pass** restores the previous snapshot until another edit replaces it.

These measures describe model agreement. To measure accuracy, compare the result with human-timed audio. Voice groups are estimates and do not identify performers.

## Export your project

Select **Analysis** for a compact ZIP or **Analysis + WAVs** to include the audio. Click **Export ZIP**. Pinokio's **Projects & exports** opens the local project folder.

| For | Files |
| --- | --- |
| Subtitles | `Lyrics.srt`, `Lyrics.vtt` |
| Video editing | `Director.md`, `Markers.csv`, `Sections.json`, `Beats.csv`, `Chords.csv` |
| Animation | `Words.json`, `Phones.json`, `Visemes.json` |
| Music production | `Pulse.mid`, `Pitch.mid`, optional WAV stems |
| Custom workflows | `MASTER_TIMELINE.json`, `Quality.json`, and after neural comparison, `NeuralTiming.json` |

JSON times are seconds from the start of the decoded recording. Pitch MIDI follows the dominant melody. The animation files contain timing data for your own rig or renderer.

## Credits

Built with [Demucs](https://github.com/facebookresearch/demucs), [Beat This!](https://github.com/CPJKU/beat_this), [Whisper](https://github.com/openai/whisper), [PocketSphinx](https://github.com/cmusphinx/pocketsphinx), [Wav2Vec2](https://pytorch.org/audio/stable/pipelines.html), [Charsiu](https://github.com/lingjzhu/Charsiu) and [Lyrics Aligner](https://github.com/schufo/lyrics-aligner). The singing encoder adapts work by Schulze-Forster and colleagues, [Phoneme Level Lyrics Alignment and Text-Informed Singing Voice Separation](https://doi.org/10.1109/TASLP.2021.3091817) ([MIT notice](docs/Lyrics-Aligner-LICENSE.txt)).

Screenshots show the Soundmark interface with example cue text. Third-party software and model weights retain their respective terms.
