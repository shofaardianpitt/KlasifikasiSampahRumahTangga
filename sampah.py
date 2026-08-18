import cv2
import numpy as np
import matplotlib.pyplot as plt
from rembg import remove
from PIL import Image

# 1. akuisisi data & ubah bg -> tsp
nama_file = "assets/sampahTiga.jpg"

input_image_pil = Image.open(nama_file)
output_image_pil = remove(input_image_pil)
rgba_original_transparent = np.array(output_image_pil)

alpha_channel = rgba_original_transparent[:, :, 3]
object_mask = (alpha_channel > 0).astype(np.uint8) * 255

img_rgb = cv2.cvtColor(cv2.imread(nama_file), cv2.COLOR_BGR2RGB)
img_hsv = cv2.cvtColor(cv2.imread(nama_file), cv2.COLOR_BGR2HSV)

# 2. deteksi garis tepi murni
edges = cv2.Canny(alpha_channel, 100, 200)
kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
closed_edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
dilated_edges = cv2.dilate(closed_edges, kernel, iterations=1)

edges_final = dilated_edges.copy()

# 3. masking putih di dalam hull
contours, _ = cv2.findContours(dilated_edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

filled_mask = np.zeros(alpha_channel.shape, dtype=np.uint8)
for cnt in contours:
    if cv2.contourArea(cnt) < 5000:
        continue
    hull = cv2.convexHull(cnt)
    cv2.drawContours(filled_mask, [hull], -1, 255, -1)

# 4. foto asli dengan bounding box
# gabungkan dulu jadi transparan sebelum digambar kotak
r_res, g_res, b_res = cv2.split(img_rgb)
rgba_result_transparent = cv2.merge([r_res, g_res, b_res, object_mask])

kategori_count = {'Organik': 0, 'Plastik': 0, 'Kertas': 0}
print(f"\n--- HASIL ANALISA WARNA {nama_file.upper()} ---")

for cnt in contours:
    area = cv2.contourArea(cnt)
    if area < 5000:
        continue
        
    hull = cv2.convexHull(cnt)
    
    mask_cnt = np.zeros(alpha_channel.shape, dtype=np.uint8)
    cv2.drawContours(mask_cnt, [cnt], -1, 255, -1)
    
    hsv_pixels = img_hsv[mask_cnt == 255]
    h_chan = hsv_pixels[:, 0]
    s_chan = hsv_pixels[:, 1]
    
    total_px = len(h_chan)
    if total_px == 0: continue
    
    ratio_kertas = np.sum(s_chan < 60) / total_px
    ratio_biru = np.sum((h_chan >= 90) & (h_chan <= 140) & (s_chan > 80)) / total_px
    ratio_merah = np.sum(((h_chan <= 10) | (h_chan >= 165)) & (s_chan > 100)) / total_px
    ratio_plastik = ratio_biru + ratio_merah
    
    # tentukan warna dengan Alpha=255 (Solid) agar kotak tidak ikut transparan
    if ratio_kertas > 0.45:
        label = "Kertas"
        color_rgba = (0, 0, 255, 255) # Biru Solid
    elif ratio_plastik > 0.40: 
        label = "Plastik"
        color_rgba = (255, 0, 0, 255) # Merah Solid
    else:
        label = "Organik"
        color_rgba = (0, 255, 0, 255) # Hijau Solid
        
    kategori_count[label] += 1
    print(f"Rasio -> Kertas: {ratio_kertas:.2f} | Plastik: {ratio_plastik:.2f} => Kategori: {label}")
    
    x, y, w, h_box = cv2.boundingRect(hull)
    
    # gambar kotak langsung di atas gambar RGBA yang sudah transparan
    cv2.rectangle(rgba_result_transparent, (x, y), (x + w, y + h_box), color_rgba, 6)
    
    # bg label dan teks
    cv2.rectangle(rgba_result_transparent, (x, max(0, y - 40)), (x + 150, y), color_rgba, -1)
    cv2.putText(rgba_result_transparent, label, (x + 10, max(25, y - 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255, 255), 2)

print(f"\n--- REKAP HASIL ---")
print(f"Organik : {kategori_count['Organik']}")
print(f"Plastik : {kategori_count['Plastik']}")
print(f"Kertas  : {kategori_count['Kertas']}\n")

# 5. visualisasi plot 2x2
titles = [
    '1. Foto Asli', 
    '2. Garis Tepi (Hasil Transparan)', 
    '3. Masking Putih Dalam Hull', 
    '4. Hasil Analisa (Kotak Utuh)'
]
images = [
    rgba_original_transparent, 
    edges_final, 
    filled_mask, 
    rgba_result_transparent
]

plt.figure(figsize=(14, 10))
for i in range(4):
    plt.subplot(2, 2, i+1)
    if i == 1 or i == 2:
        plt.imshow(images[i], cmap='gray')
    else:
        plt.imshow(images[i])
    plt.title(titles[i], fontsize=14, pad=12)
    plt.axis('off')

plt.tight_layout()
plt.show()