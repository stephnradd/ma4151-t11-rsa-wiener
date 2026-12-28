# ma4151-t11-rsa-wiener
Sumber Kode Tugas Besar MA4151 Kriptografi 2026/2027 Kelompok 10

## Susunan Kode
- /data: Lokasi output kode disimpan (file .csv dan plot)
- /scripts: Kode utama untuk menjalankan seluruh kode dan meng-_generate_ plot
- /src: Kode-kode utama sebagai pondasi menjalankan kode di /tests
- /tests: Kode yang digunakan untuk menjalankan uji coba RSA-CRT

## Hal-Hal yang perlu disiapkan
Sebelum menjalankan kode ini di komputer Anda, pastikan _dependencies_ berikut sudah terpasang:
- `git` (Unduh melalui web resmi Git)
- `python` (Pastikan "Add to PATH" sudah dicentang, jika belum dapat ditambahkan manual melalui "Edit Environment Variables" di pengaturan Windows)
- paket `pytest` (Install melalui perintah `pip install pytest`)

## Langkah-Langkah Menjalankan Kode
1. Fork repositori ini dengan perintah `git clone https://github.com/stephnradd/ma4151-t11-rsa-wiener`
2. Pasang dependensi dengan `pip install -r requirements.txt`
3. Dari root directory fork, klik kanan lalu pilih `Open in Terminal`
4. Jalankan perintah ini `python scripts/run_all.py`
5. Output kode ini ada di /data

Terima kasih!