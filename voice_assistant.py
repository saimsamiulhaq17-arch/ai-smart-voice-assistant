
import webbrowser
import datetime
import subprocess
import sounddevice as sd
import soundfile as sf
import numpy as np
import time

from scipy.signal import resample_poly
from openwakeword.model import Model
from whisper_module import speech_to_text


# Speak response using Mac voice
def speak(text):
    subprocess.run(["say", text], check=False)
    time.sleep(0.30)



# Process voice commands
def process_command(command):

    import re

    command = command.lower().strip()
    command = re.sub(r"[^\w\s]", "", command)

    if not command:
        return "I did not hear anything. Please try again."

    # Time command
    if "time" in command:

        current_time = datetime.datetime.now().strftime("%I:%M %p")
        response = "The current time is " + current_time

    # Date command
    elif "date" in command or "today" in command:

        current_date = datetime.datetime.now().strftime("%B %d, %Y")
        response = "Today's date is " + current_date

    # Website commands
    elif "google" in command and ("open" in command or "launch" in command):
        webbrowser.open("https://www.google.com")
        response = "Opening Google"

    elif "youtube" in command and ("open" in command or "launch" in command):
        webbrowser.open("https://www.youtube.com")
        response = "Opening YouTube"

    else:

        # Application names and their aliases
        applications = {
            "WhatsApp": (
                "/Applications/WhatsApp.app",
                ["whatsapp", "whats app"]
            ),

            "Microsoft Word": (
                "/Applications/Microsoft Word.app",
                ["microsoft word", "word"]
            ),

            "Microsoft Excel": (
                "/Applications/Microsoft Excel.app",
                ["microsoft excel", "excel"]
            ),

            "Microsoft PowerPoint": (
                "/Applications/Microsoft PowerPoint.app",
                ["microsoft powerpoint", "powerpoint", "power point"]
            ),

            "Microsoft OneNote": (
                "/Applications/Microsoft OneNote.app",
                ["microsoft onenote", "onenote", "one note"]
            ),

            "Microsoft Outlook": (
                "/Applications/Microsoft Outlook.app",
                ["microsoft outlook", "outlook"]
            ),

            "Visual Studio Code": (
                "/Applications/Visual Studio Code.app",
                ["visual studio code", "vs code", "vscode"]
            ),

            "IntelliJ IDEA": (
    "/Applications/IntelliJ IDEA.app",
    [
        "intellij idea",
        "intellij",
        "tellage ideas",
        "and tellage ideas",
        "entnu ge idea",
        "entnu ji idea"
    ]
),

            "MySQL Workbench": (
                "/Applications/MySQLWorkbench.app",
                ["mysql workbench", "mysql"]
            ),

            "Wireshark": (
    "/Applications/Wireshark.app",
    [
        "wireshark",
        "wire shark",
        "and wire shark",
        "wireshot",
        "wire shot"
    ]
),

            "ChatGPT": (
                "/Applications/ChatGPT.app",
                ["chatgpt", "chat gpt"]
            ),

            "Anaconda Navigator": (
                "/Applications/Anaconda-Navigator.app",
                ["anaconda navigator", "anaconda"]
            ),

            "Safari": (
                "/Applications/Safari.app",
                ["safari"]
            ),

            "Calculator": (
                "/System/Applications/Calculator.app",
                ["calculator"]
            ),

            "Notes": (
                "/System/Applications/Notes.app",
                ["notes", "note"]
            )
        }

       
        # Check whether user requested an application
        close_requested = any(
            word in command
            for word in ["close", "quit"]
        )

        action_requested = any(
            word in command
            for word in ["open", "launch", "start"]
        ) or any(
            alias in command
            for app_name, (app_path, aliases) in applications.items()
            for alias in aliases
        )

        selected_app = None

        # Find selected application
        for app_name, (app_path, aliases) in applications.items():

            aliases = sorted(aliases, key=len, reverse=True)

            for alias in aliases:

                if alias in command:
                    selected_app = (app_name, app_path)
                    break

            if selected_app:
                break

        # Close selected application
        if close_requested and selected_app:

            app_name, app_path = selected_app

            try:
                subprocess.run(
                    [
                        "osascript",
                        "-e",
                        f'tell application "{app_name}" to quit'
                    ],
                    check=True,
                    capture_output=True,
                    text=True
                )

                response = "Closing " + app_name

            except Exception as error:

                response = "Could not close " + app_name + ". " + str(error)

        # Open selected application
        elif action_requested and selected_app:

            app_name, app_path = selected_app

            try:
                subprocess.run(
                    ["open", "-a", app_path],
                    check=True,
                    capture_output=True,
                    text=True
                )

                response = "Opening " + app_name

            except Exception as error:

                response = "Could not open " + app_name + ". " + str(error)

        elif "exit" in command or "stop" in command:

            response = "Goodbye! Have a nice day."

        else:

            response = "Sorry, I did not understand your command."


    speak(response)

    return response



# Existing Gradio voice assistant function
def voice_assistant(audio_file):

    if audio_file is None:
        return "Please record your voice first."

    command = speech_to_text(audio_file).strip()

    if not command:
        return "No speech detected. Please try again."

    response = process_command(command)

    return (
        "You said: " + command +
        "\n\nAssistant: " + response
    )


# Continuous Wake Word Assistant
def continuous_voice_assistant():

    print("\nLoading wake word model...")

    model = Model(
        wakeword_models=["hey_jarvis"],
        inference_framework="onnx"
    )

    print("Wake word model loaded successfully!")
    print("\nMEHRA VOICE ASSISTANT IS READY!")
    print("Say: Hey Jarvis")
    print("Press CTRL + C to stop.")

    sample_rate = 48000
    chunk_size = 3840

    try:

        while True:

            detected = False

            # Continuously listen for wake word
            with sd.InputStream(
                samplerate=sample_rate,
                channels=1,
                dtype="int16",
                device=0,
                blocksize=chunk_size
            ) as stream:

                while True:

                    audio, overflowed = stream.read(chunk_size)

                    audio_16k = resample_poly(
                        audio[:, 0].astype(np.float32),
                        1,
                        3
                    ).astype(np.int16)

                    prediction = model.predict(audio_16k)

                    score = float(prediction["hey_jarvis"])

                    if score > 0.30:

                        print("\nWake word detected!")
                        print("Confidence:", round(score, 3))

                        detected = True
                        model.reset()
                        break

            if detected:

                speak("Yes, I am listening.")

                print("\nMehra: Yes, I am listening.")
                print("Speak your command now...")

                # Record voice command
                command_audio = sd.rec(
                    int(6 * sample_rate),
                    samplerate=sample_rate,
                    channels=1,
                    dtype="int16",
                    device=0
                )

                sd.wait()

                # Save recorded command
                audio_file = "wake_command.wav"

                sf.write(
                    audio_file,
                    command_audio,
                    sample_rate
                )

                print("\nProcessing your command...")

                command = speech_to_text(audio_file).strip()

                print("You said:", command)

                response = process_command(command)

                print("Mehra:", response)

                if "exit" in command.lower() or "stop" in command.lower():
                    print("\nMehra stopped.")
                    break

    except KeyboardInterrupt:

        print("\nMehra voice assistant stopped.")


if __name__ == "__main__":

    continuous_voice_assistant()
