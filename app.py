import os
import time
import tempfile
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import FileResponse
from typing import List
import uvicorn
import torch
from vibevoice.processor.vibevoice_processor import VibeVoiceProcessor
from vibevoice.modular.modeling_vibevoice_inference import VibeVoiceForConditionalGenerationInference
from demo.inference_from_file import VoiceMapper, parse_txt_script  # Adjust import based on your script location

app = FastAPI(title="VibeVoice Inference API")


@app.post("/generate-audio/")
async def generate_audio(
    txt_file: UploadFile = File(...),
    model_path: str = Form(...),
    speaker_names: List[str] = Form(["Bowen_man"]),  # Default speaker
):
    # Save uploaded file to a temp file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".txt") as temp_txt:
        temp_txt.write(await txt_file.read())
        temp_txt_path = temp_txt.name

    # Parse text
    with open(temp_txt_path, 'r', encoding='utf-8') as f:
        txt_content = f.read()

    scripts, speaker_numbers = parse_txt_script(txt_content)
    if not scripts:
        return {"error": "No valid speaker lines found in text."}

    # Speaker mapping
    speaker_name_mapping = {}
    for i, name in enumerate(speaker_names, 1):
        speaker_name_mapping[str(i)] = name

    # Voice mapping
    voice_mapper = VoiceMapper()
    voice_samples = []
    actual_speakers = []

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

    # Save result
    output_filename = os.path.splitext(os.path.basename(temp_txt_path))[0] + "_generated.wav"
    output_path = os.path.join(tempfile.gettempdir(), output_filename)
    
    processor.save_audio(outputs.speech_outputs[0], output_path=output_path)

    return FileResponse(output_path, media_type="audio/wav", filename=output_filename)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8007)