import requests
import os

# Define the API endpoint
url = 'http://localhost:5000/generate'

# Define the path to the images
image_folder = '/home/spiderman/Desktop/hackthon/img'
image_files = []

# Get the first few images from the img folder
if os.path.exists(image_folder):
    files = sorted(os.listdir(image_folder))
    for f in files:
        if f.lower().endswith(('.jpg', '.jpeg', '.png')):
            image_files.append(os.path.join(image_folder, f))
            if len(image_files) >= 3: # Limit to 3 images for testing
                break

if not image_files:
    print("No images found for testing.")
    exit()

print(f"Testing with images: {image_files}")

# Prepare the files for the request
files_to_upload = []
for img_path in image_files:
    files_to_upload.append(('images', (os.path.basename(img_path), open(img_path, 'rb'), 'image/jpeg')))

# Send the POST request
try:
    response = requests.post(url, files=files_to_upload, data={'desired_words': 100})
    
    if response.status_code == 200:
        print("\nSuccess!")
        data = response.json()
        print(f"\n=== Title ===\n{data.get('title')}")
        print(f"\n=== Word Count ===\n{data.get('word_count')}")
        print(f"\n=== Story ===\n{data.get('story')}")
        
        print("\n=== Captions ===")
        for i, cap in enumerate(data.get('captions', [])):
            print(f"{i+1}. {cap}")
            
        print("\n=== Character Groups ===")
        names_map = data.get('names_map', {})
        traits = data.get('traits', {})
        for gid, idxs in data.get('groups', {}).items():
            name = names_map.get(gid, f"Character_{gid}")
            t = traits.get(gid, [])
            print(f"Group {gid} ({name}): Images {idxs} -> Traits: {t}")
    else:
        print(f"\nError: {response.status_code}")
        print(response.text)

except requests.exceptions.ConnectionError:
    print("\nCould not connect to the server. Make sure the Flask app is running.")

finally:
    # Close file handles
    for _, (name, f, _) in files_to_upload:
        f.close()
