import whisper
import cohere
from gtts import gTTS
import os

# Replace this with your real API key before running
api_key ="use-your-cohere-api-key-here"

# Connect to Cohere
co = cohere.Client(api_key)

# Load Whisper model
model = whisper.load_model("base")

# Transcribe audio to text
result = model.transcribe("audio/input.wav")
text = result["text"]

print("\n the audio:")
print(text)

# Send text to Cohere for response
response = co.generate(
    model="command-xlarge",
    prompt=text,
    max_tokens=100
)

# Get the AI response
reply = response.generations[0].text.strip()

print("\n AI Response:")
print(reply)

# Convert response to speech
tts = gTTS(reply, lang="en")
tts.save("output/response.mp3")

# Play the audio response 
os.system("start output/response.mp3")
print("\n Audio response saved to: output/response.mp3")