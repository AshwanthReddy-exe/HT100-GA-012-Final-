import json
import os

notebook_path = '/home/spiderman/Desktop/hackthon/off.ipynb'

def patch_notebook():
    with open(notebook_path, 'r', encoding='utf-8') as f:
        nb = json.load(f)

    cells = nb['cells']
    
    cleanup_code = "\n    # Cleanup memory\n    del model\n    del processor\n    import gc\n    gc.collect()\n    torch.cuda.empty_cache()\n"
    cleanup_code_phi = "\n    # Cleanup memory\n    del model\n    del tok\n    import gc\n    gc.collect()\n    torch.cuda.empty_cache()\n"

    for cell in cells:
        if cell['cell_type'] == 'code':
            source = cell['source']
            new_source = []
            modified = False
            
            # Join source lines to make it easier to search
            full_source = "".join(source)
            
            if "def blip_caption(images):" in full_source:
                print("Patching blip_caption...")
                # Find the return statement and insert cleanup before it
                lines = full_source.splitlines(keepends=True)
                for i, line in enumerate(lines):
                    if "return caps" in line:
                        # Insert cleanup before return
                        # We need to match indentation
                        indent = line[:line.find("return")]
                        cleanup_lines = [indent + l + "\n" for l in cleanup_code.split("\n") if l.strip()]
                        # Insert before the return line
                        lines[i:i] = cleanup_lines
                        modified = True
                        break
                cell['source'] = lines

            elif "def clip_embeddings(images):" in full_source:
                print("Patching clip_embeddings...")
                lines = full_source.splitlines(keepends=True)
                for i, line in enumerate(lines):
                    if "return np.stack(embs)" in line:
                        indent = line[:line.find("return")]
                        cleanup_lines = [indent + l + "\n" for l in cleanup_code.split("\n") if l.strip()]
                        lines[i:i] = cleanup_lines
                        modified = True
                        break
                cell['source'] = lines
                
            elif "def phi_story(prompt):" in full_source:
                print("Patching phi_story...")
                lines = full_source.splitlines(keepends=True)
                for i, line in enumerate(lines):
                    if "return story" in line:
                        indent = line[:line.find("return")]
                        cleanup_lines = [indent + l + "\n" for l in cleanup_code_phi.split("\n") if l.strip()]
                        lines[i:i] = cleanup_lines
                        modified = True
                        break
                cell['source'] = lines

    with open(notebook_path, 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=1)
    
    print("Notebook patched successfully.")

if __name__ == "__main__":
    patch_notebook()
