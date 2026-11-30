import librosa 
import numpy as np
from pathlib import Path
import wave
from pydub import AudioSegment
import uuid


angry = {}
disgusted = {}
fearful = {}
happy = {}
neutral = {}
sad = {}
surprised = {}


def is_wav(self, audio_path):
    try:
        with wave.open(audio_path, 'rb') as wf:
            return True
    except (wave.Error, EOFError, FileNotFoundError):
        return False


def convert_to_wav(audio_path: str, output_path: str = '.'):

    unique_filename = f"{uuid.uuid4()}.wav"
    output_path = Path(output_path) / unique_filename

    audio = AudioSegment.from_file(audio_path)

    audio.export(output_path, format="wav")

    return str(output_path)

def load_training(self):
    audio_root = Path(__file__).resolve().parent / "Emotions"

    spectograms = []
    labels = []

    for emotion in sorted(audio_root.iterdir()):
        if not emotion.is_dir():
            continue

        for wav_path in sorted(emotion.glob("*.wav")):
            audio, sample_rate = librosa.load(wav_path, sr=10000, mono=True)

            mel_power = librosa.feature.melspectrogram(
                y = audio,
                sr = sample_rate,
                n_fft = 512,
                hop_length = 160,
                n_mels=24
            )
            
            log_mel = librosa.power_to_db(mel_power, ref=1.0)
            spectograms.append(log_mel)
            labels.append(emotion.name.lower())

    return spectograms, labels


def load_ext(self):
    pass

