import os
import json

def write_output_for_image(image_path, regions, output_dir='outputs'):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    filename = os.path.basename(image_path)
    out = {"file_name": filename, "regions": regions}
    outpath = os.path.join(output_dir, os.path.splitext(filename)[0] + '.json')
    with open(outpath, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    return outpath
