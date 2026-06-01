"""Tugas akhir semester
Implementasikan metode pengenalan pola untuk data berupa citra atau video.
Kelas permasalahan boleh berupa clustering, localization and detection, klasifikasi, atau recognition.
Fitur yang dipakai boleh handcrafted saja atau gabungan fitur handcrafted dan konvolusi.
Tidak diperbolehkan menggunakan fitur konvolusi saja.
Tugas ini adalah tugas kelompok dengan setiap kelompok terdiri dari dua mahasiswa.
Penilaian tugas ini akan dilakukan dalam bentuk presentasi dan laporan tugas.
Presentasi dijadwalkan pada minggu terakhir kuliah (2 Juni 2026).
Laporan tugas diupload ke Simaster sesuai dengan waktu yang diberikan."""

import cv2
import numpy as np
import os

def resize_image(image, max_width=800):
    """Mengecilkan gambar agar proses cepat dan pas di layar"""
    tinggi, lebar = image.shape[:2]
    if lebar > max_width:
        rasio = max_width / lebar
        dimensi_baru = (max_width, int(tinggi * rasio))
        return cv2.resize(image, dimensi_baru, interpolation=cv2.INTER_AREA)
    return image

def clean_mask(mask):
    """Membersihkan noise pada mask menggunakan morphological operations"""
    kernel = np.ones((5, 5), np.uint8)
    mask_cleaned = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask_cleaned = cv2.morphologyEx(mask_cleaned, cv2.MORPH_CLOSE, kernel)
    return mask_cleaned

def detect_ripe_tomatoes(image_path):
    print(f"\nMembaca dan memproses gambar: {image_path} ...")
    img = cv2.imread(image_path)
    
    if img is None:
        print(f"❌ Gambar {image_path} tidak ditemukan!")
        return False

    # 1. PERSIAPAN GAMBAR (GAMBAR 1 & 4)
    img_resized = resize_image(img, max_width=800)
    
    # Kanvas untuk Gambar 4 (Hasil Deteksi Akhir)
    detected_image = img_resized.copy() 
    # Kanvas untuk Gambar 3 (Hasil Segmentasi)
    output_image = np.zeros_like(img_resized)

    # 2. ENHANCEMENT (GAMBAR 2)
    img_blurred = cv2.medianBlur(img_resized, 7) 
    hsv = cv2.cvtColor(img_blurred, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    s_boosted = cv2.add(s, 30) 
    hsv_enhanced = cv2.merge([h, s_boosted, v])
    contrast_enhanced = cv2.equalizeHist(v)
    all_enhanced = cv2.merge([h, s_boosted, contrast_enhanced])
    img_enhanced_bgr = cv2.cvtColor(all_enhanced, cv2.COLOR_HSV2BGR)

    # 3. COLOR SEGMENTATION (GAMBAR 3)
    mask_red1 = cv2.inRange(all_enhanced, np.array([0, 100, 80]), np.array([15, 255, 255]))
    mask_red2 = cv2.inRange(all_enhanced, np.array([170, 100, 80]), np.array([179, 255, 255]))
    mask_red = cv2.bitwise_or(mask_red1, mask_red2)
    mask_yellow = cv2.inRange(all_enhanced, np.array([16, 50, 50]), np.array([25, 255, 255]))
    mask_green = cv2.inRange(all_enhanced, np.array([26, 40, 40]), np.array([85, 255, 255]))

    mask_red = clean_mask(mask_red)
    mask_yellow = clean_mask(mask_yellow)
    mask_green = clean_mask(mask_green)

    mask_known_colors = mask_red | mask_yellow | mask_green
    mask_others = cv2.bitwise_not(mask_known_colors)

    output_image[mask_red > 0]    = [0, 0, 255]     # Merah
    output_image[mask_yellow > 0] = [0, 255, 255]   # Kuning
    output_image[mask_green > 0]  = [0, 255, 0]     # Hijau
    output_image[mask_others > 0] = [128, 128, 128] # Abu-abu

    # 4. DETEKSI BENTUK BULAT PADA AREA MERAH (GAMBAR 4)
    contours, _ = cv2.findContours(mask_red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    tomat_matang_ditemukan = False
    font = cv2.FONT_HERSHEY_SIMPLEX
    
    for cnt in contours:
        # --- CARA PRO: Gunakan Convex Hull ---
        # Bungkus kontur yang kasar menjadi poligon mulus (seperti ditali karet gelang)
        hull = cv2.convexHull(cnt)
        
        # Sekarang hitung Luas dan Keliling dari bungkusannya (hull), BUKAN kontur aslinya
        area = cv2.contourArea(hull)
        
        if area > 5000: 
            keliling = cv2.arcLength(hull, True)
            if keliling == 0: 
                continue
            
            # Hitung Circularity menggunakan hull
            circularity = 4 * np.pi * (area / (keliling * keliling))
            
            # Threshold bisa tetap di 0.2 atau dinaikkan sedikit ke 0.3 karena bentuk sudah mulus
            if circularity > 0.2:
                tomat_matang_ditemukan = True
                x, y, w, h = cv2.boundingRect(hull) # Bounding box juga dari hull
                cv2.rectangle(detected_image, (x, y), (x+w, y+h), (0, 255, 0), 4)
                cv2.putText(detected_image, "MATANG", (x, y - 10), font, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
    
    # Beri status keseluruhan di Gambar 4
    if tomat_matang_ditemukan:
        print("🎉 ADA TOMAT YANG SIAP PANEN YAY! 🎉")
        cv2.putText(detected_image, "STATUS: SIAP PANEN YAY!", (30, 50), font, 1.2, (0, 255, 0), 3, cv2.LINE_AA)
    else:
        print("Belum ada tomat merah yang cukup besar/bulat.")
        cv2.putText(detected_image, "STATUS: BELUM SIAP", (30, 50), font, 1.2, (0, 0, 255), 3, cv2.LINE_AA)

    # 5. MENAMPILKAN HASIL (GRID 2x2)
    # Tambahkan teks label di pojok kiri atas
    cv2.putText(img_resized, "1. FOTO ASLI", (10, 40), font, 1, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(img_enhanced_bgr, "2. ENHANCEMENT", (10, 40), font, 1, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(output_image, "3. SEGMENTATION", (10, 40), font, 1, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(detected_image, "4. DETECTED TOMATO", (10, 90), font, 1, (255, 255, 255), 2, cv2.LINE_AA)

    # Susun Grid: Baris Atas dan Baris Bawah
    baris_atas = np.hstack((img_resized, img_enhanced_bgr))
    baris_bawah = np.hstack((output_image, detected_image))
    
    # Gabungkan vertikal
    gabungan_grid = np.vstack((baris_atas, baris_bawah))
    nama_jendela = "Analisis Tomat - Grid 2x2"
    cv2.namedWindow(nama_jendela, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    
    # Kecilkan ukuran window awal ke ukuran yang lebih ramah di layar
    cv2.resizeWindow(nama_jendela, 900, 700) 
    
    cv2.imshow(nama_jendela, gabungan_grid)
    
    # Save gambarnya 
    # (Diperbaiki sedikit agar tidak menimpa file dari OS berbeda)
    nama_file_save = os.path.basename(image_path).replace(".jpg", "_final_grid.jpg").replace(".png", "_final_grid.png")
    cv2.imwrite(nama_file_save, gabungan_grid)
    
    print(f"Hasil grid disimpan sebagai {nama_file_save}.")
    print("Tekan 'q' untuk KELUAR, atau sembarang tombol untuk LANJUT ke foto berikutnya.")
    
    # Menunggu input tombol dari pengguna
    key = cv2.waitKey(0) & 0xFF
    cv2.destroyAllWindows()

    # Cek apakah tombol yang ditekan adalah 'q' atau 'Esc'
    if key == ord('q') or key == 27:
        return True  # Sinyal untuk berhenti
    
    return False # Sinyal untuk lanjut

if __name__ == "__main__":
    folder_path = "train/images"
    
    # Cek eksistensi folder sebelum looping
    if not os.path.exists(folder_path):
        print(f"❌ Folder '{folder_path}' tidak ditemukan! Pastikan path-nya benar.")
    else:
        print(f"Memulai deteksi batch pada folder: {folder_path}")
        
        for filename in os.listdir(folder_path):
            if filename.endswith(".jpg") or filename.endswith(".png"):
                image_path = os.path.join(folder_path, filename)
                
                # Jalankan fungsi dan tangkap sinyalnya
                berhenti = detect_ripe_tomatoes(image_path)
                
                # Hentikan loop jika pengguna menekan 'q'
                if berhenti:
                    print("\n🛑 Proses dihentikan oleh pengguna.")
                    break
        else:
            print("\n✅ Semua foto di dalam folder selesai diproses.")