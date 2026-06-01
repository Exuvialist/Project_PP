import cv2
import os

def manual_evaluator(folder_path):
    # Kamus untuk menyimpan jumlah
    tally = {'TP': 0, 'TN': 0, 'FP': 0, 'FN': 0}

    # Mengambil daftar semua file gambar di dalam folder
    valid_extensions = ('.png', '.jpg', '.jpeg')
    images = [f for f in os.listdir(folder_path) if f.lower().endswith(valid_extensions)]

    if not images:
        print(f"❌ Tidak ada gambar ditemukan di folder: {folder_path}")
        return

    print("=== ALAT EVALUASI MANUAL ===")
    print("Tekan tombol berikut pada keyboard saat gambar muncul:")
    print(" [1] -> True Positive (TP)  : Ada tomat matang & sistem bilang SIAP PANEN YAY!")
    print(" [2] -> True Negative (TN)  : Tidak ada tomat matang & sistem bilang BELUM SIAP")
    print(" [3] -> False Positive (FP) : Tidak ada tomat matang, TAPI sistem bilang SIAP PANEN YAY! (Salah deteksi)")
    print(" [4] -> False Negative (FN) : Ada tomat matang, TAPI sistem bilang BELUM SIAP (Terlewat)")
    print(" [q] -> Keluar/Berhenti lebih awal")
    print("============================\n")

    cv2.namedWindow("Evaluasi Cepat", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Evaluasi Cepat", 900, 700)

    for i, filename in enumerate(images):
        img_path = os.path.join(folder_path, filename)
        img = cv2.imread(img_path)

        if img is None:
            continue

        # Tambahkan teks panduan langsung di atas gambar agar kamu tidak lupa tombolnya
        cv2.rectangle(img, (10, 10), (700, 80), (0, 0, 0), -1) # Background hitam untuk teks
        cv2.putText(img, f"Gambar {i+1}/{len(images)}: {filename}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(img, "TEKAN: [1]:TP | [2]:TN | [3]:FP | [4]:FN | [Q]:Quit", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.imshow("Evaluasi Cepat", img)

        while True:
            key = cv2.waitKey(0) & 0xFF
            if key == ord('1'):
                tally['TP'] += 1
                print(f"[{i+1}/{len(images)}] {filename} -> TP")
                break
            elif key == ord('2'):
                tally['TN'] += 1
                print(f"[{i+1}/{len(images)}] {filename} -> TN")
                break
            elif key == ord('3'):
                tally['FP'] += 1
                print(f"[{i+1}/{len(images)}] {filename} -> FP")
                break
            elif key == ord('4'):
                tally['FN'] += 1
                print(f"[{i+1}/{len(images)}] {filename} -> FN")
                break
            elif key == ord('q') or key == 27: # 27 adalah tombol ESC
                print("\n🛑 Evaluasi dihentikan lebih awal oleh pengguna.")
                cv2.destroyAllWindows()
                print_results(tally)
                return

    cv2.destroyAllWindows()
    print("\n✅ Evaluasi selesai untuk semua gambar!")
    print_results(tally)

def print_results(tally):
    print("\n=== HASIL EVALUASI AKHIR ===")
    print(f"Total True Positive (TP)  : {tally['TP']}")
    print(f"Total True Negative (TN)  : {tally['TN']}")
    print(f"Total False Positive (FP) : {tally['FP']}")
    print(f"Total False Negative (FN) : {tally['FN']}")

    total_terdeteksi = tally['TP'] + tally['FP']
    total_sebenarnya = tally['TP'] + tally['FN']

    # Mencegah error pembagian dengan nol
    precision = tally['TP'] / total_terdeteksi if total_terdeteksi > 0 else 0
    recall = tally['TP'] / total_sebenarnya if total_sebenarnya > 0 else 0

    print("\n=== METRIK PERFORMA ===")
    print(f"Precision : {precision * 100:.2f}%")
    print(f"Recall    : {recall * 100:.2f}%")
    print("============================")
    print("Tinggal salin (copy-paste) metrik di atas ke laporanmu. Semangat!")

if __name__ == "__main__":
    # PASTIKAN mengubah 'hasil_deteksi' dengan nama folder tempat gambar grid mu berada
    FOLDER_EVALUASI = "hasil" 
    
    if not os.path.exists(FOLDER_EVALUASI):
        print(f"❌ Folder '{FOLDER_EVALUASI}' tidak ditemukan! Buat foldernya dan masukkan gambarnya.")
    else:
        manual_evaluator(FOLDER_EVALUASI)