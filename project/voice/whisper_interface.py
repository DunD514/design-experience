import os

# Try to import whisper library, fallback to mock/text input if unavailable
HAS_WHISPER = False
try:
    import whisper
    HAS_WHISPER = True
except ImportError:
    pass

class WhisperVoiceInterface:
    """
    Interfaces with OpenAI Whisper for Speech-to-Text translation.
    Provides fallback to console-based command input if Whisper is missing.
    """
    def __init__(self, model_name="tiny"):
        self.model_name = model_name
        self.model = None

        if HAS_WHISPER:
            print(f"[Voice] Initializing Whisper with model size: '{self.model_name}'...")
            try:
                self.model = whisper.load_model(self.model_name)
                print("[Voice] Whisper model loaded successfully.")
            except Exception as e:
                print(f"[Voice] Warning: Failed to load Whisper model: {e}. Falling back to text mode.")
                self.model = None
        else:
            print("[Voice] 'whisper' library not installed. Using text-input terminal fallback.")

    def transcribe(self, audio_file_path):
        """
        Transcribes an audio file into a text string.
        """
        if not HAS_WHISPER or self.model is None:
            print("[Voice] Whisper is unavailable. Cannot transcribe audio files.")
            return ""

        if not os.path.exists(audio_file_path):
            print(f"[Voice] Audio file not found at {audio_file_path}")
            return ""

        print(f"[Voice] Transcribing {audio_file_path} using Whisper...")
        try:
            result = self.model.transcribe(audio_file_path)
            transcript = result.get("text", "").strip()
            print(f"[Voice] Transcription: \"{transcript}\"")
            return transcript
        except Exception as e:
            print(f"[Voice] Transcription error: {e}")
            return ""

    def get_user_command(self):
        """
        Prompts the user for a voice command.
        Falls back to terminal text input if Whisper is not initialized.
        """
        if not HAS_WHISPER or self.model is None:
            # Console fallback
            command = input("\nEnter voice command text (e.g., 'Find the bottle'): ").strip()
            return command
        else:
            # In a real Jetson deployment, you would record 3-5 seconds of microphone audio
            # to a temporary wav file and then transcribe it.
            # Here we provide a text-prompt fallback or simulation hook.
            print("\n[Voice] Whisper is active! Enter text to simulate voice or type 'record' to simulate microphone.")
            command = input("Voice Command Input: ").strip()
            return command
