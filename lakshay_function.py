import asyncio 
import os
import time
import tempfile
import io 
# from fastapi.responses import FileResponse
from typing import List
import uvicorn
import torch
from vibevoice.processor.vibevoice_processor import VibeVoiceProcessor
from vibevoice.modular.modeling_vibevoice_inference import VibeVoiceForConditionalGenerationInference
from demo.inference_from_file import VoiceMapper, parse_txt_script  # Adjust import based on your script location
from pydub import AudioSegment
from pydub.playback import play
import soundfile as sf
import numpy as np
import sounddevice as sd

async def making(model_path, speaker_names, text_input):
    print(f"889 - started executing . ")
    scripts, speaker_numbers = parse_txt_script(text_input)
    if not scripts:
        return {"error": "No valid speaker lines found in text."}

    # Speaker mapping
    speaker_name_mapping = {}
    for i, name in enumerate(speaker_names, 1):
        speaker_name_mapping[str(i)] = name

    voice_mapper = VoiceMapper()
    voice_samples = []
    actual_speakers = []
    print(f"889 - Midway executed  . ")
    seen = set()
    for speaker_num in speaker_numbers:
        if speaker_num not in seen:
            seen.add(speaker_num)
            speaker_name = speaker_name_mapping.get(speaker_num, f"Speaker {speaker_num}")
            voice_path = voice_mapper.get_voice_path(speaker_name)
            voice_samples.append(voice_path)
            actual_speakers.append(speaker_name)

    # Prepare inputs
    full_script = '\n'.join(scripts)
    print(f"full_scriptv = {full_script}")
    processor = VibeVoiceProcessor.from_pretrained(model_path)
    model = VibeVoiceForConditionalGenerationInference.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map='cuda' if torch.cuda.is_available() else 'cpu',
        attn_implementation='flash_attention_2',
    )
    model.eval()
    model.set_ddpm_inference_steps(num_steps=10)

    inputs = processor(
        text=[full_script],
        voice_samples=[voice_samples],
        padding=True,
        return_tensors="pt",
        return_attention_mask=True,
    )

    # Generate
    start_time = time.time()
    outputs = model.generate(
        **inputs,
        cfg_scale=1.3,
        tokenizer=processor.tokenizer,
        generation_config={'do_sample': False},
        verbose=False
    )
    duration = time.time() - start_time
    if not outputs.speech_outputs or outputs.speech_outputs[0] is None:
        return {"error": "Failed to generate audio."}
    # TODO: HERE 

    audio_segments_in_tensors = outputs.speech_outputs[0].detach().cpu().float()

    audio_segments_in_numpy = audio_segments_in_tensors.numpy()
    # io.BytesIO()
    ## ------- Apporahc of saving it first in the Buffer, 
    # print(f"writing in Buffer MEm")
    # audio_bytes = io.BytesIO()

    # # sf.write(audio_bytes, audio_segments_in_numpy, samplerate=22050, format="WAV") 
    # # sf.write(audio_bytes, audio_segments_in_numpy, samplerate=22050, format="WAV", subtype="PCM_16")
    # with sf.SoundFile(
    # audio_bytes,
    # mode="w",
    # samplerate=22050,
    # channels=1 if audio_segments_in_numpy.ndim == 1 else audio_segments_in_numpy.shape[1],
    # format="WAV",
    # subtype="PCM_16",
    # ) as f:
    #     f.write(audio_segments_in_numpy)
    # # processor.save_audio(outputs.speech_outputs[0], output_path=audio_bytes)
    # # processor.save_audio(outputs.speech_outputs[0], output_path=audio_bytes)
    # audio_bytes.seek(0)
    # ------------------- 

    # return audio_bytes
    print(f"556 - going to play")

    

    # in the outputs.speech_outputs[0] have tpype = Tensors not in Numpy array
    # -------
    # audio_segment = AudioSegment.from_file(audio_bytes, format="wav")
    # print(f"waveAudio = {audio_segment}")
    # play(audio_segment)
    # ---------

    # audio_np = outputs.speech_outputs[0].cpu().numpy()
    # audio_np = outputs.speech_outputs[0].to(torch.float32).cpu().numpy()
    # Convert tensor -> numpy (float32, 1D mono)
    audio_np = outputs.speech_outputs[0].detach().cpu().float().numpy()

    print("Audio shape:", audio_np.shape)
    print("Dtype:", audio_np.dtype)

    # If shape is (N, 1), squeeze it to (N,)
    if audio_np.ndim > 1 and audio_np.shape[1] == 1:
        audio_np = audio_np.squeeze(1)

# Play directly
    sd.play(audio_np, samplerate=22050)
    sd.wait()

asyncio.run(making(model_path="VibeVoice-1.5B", speaker_names=["Alice"], text_input="Speaker 1: Good morning, everyone. I hope you're all doing well today. I just wanted to take a moment to talk about the importance of staying curious and open-minded. In a world that's constantly changing, it's our ability to adapt and keep learning that keeps us ahead. Whether it's reading a new book, exploring a different culture, or just having a conversation with someone who thinks differently—these experiences shape who we are. So, let's not be afraid to ask questions and challenge what we think we know."))

# audio_data = making(model_path="VibeVoice-1.5B", speaker_names=["Alice"], text_input="Speaker 1: Good morning, everyone. I hope you're all doing well today. I just wanted to take a moment to talk about the importance of staying curious and open-minded. In a world that's constantly changing, it's our ability to adapt and keep learning that keeps us ahead. Whether it's reading a new book, exploring a different culture, or just having a conversation with someone who thinks differently—these experiences shape who we are. So, let's not be afraid to ask questions and challenge what we think we know.")

# async def main():
#     audio_data = await making(
#         model_path="VibeVoice-1.5B",
#         speaker_names=["Alice"],
#         text_input="Speaker 1: Hello!"
#     )
#     # print(audio_data)

# # Then run the async main
# import asyncio
# asyncio.run(main())