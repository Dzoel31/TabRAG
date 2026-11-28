# TabRAG 🚀

TabRAG (Tanya Bareng RAG) adalah aplikasi Streamlit untuk mengunggah dokumen dan bertanya menggunakan pendekatan RAG (Retrieval-Augmented Generation). Chat memakai endpoint model OpenAI-compatible; vector store yang tersedia adalah Elasticsearch, Milvus, dan Qdrant.

## Fitur ✨

- **Unggah Dokumen** 📄: Pengguna dapat mengunggah dokumen dalam format PDF.
- **Query Dokumen** ❓: Pengguna dapat mengajukan pertanyaan terkait dokumen yang telah diunggah.
- **Backend vector store** 🔎: Mendukung Elasticsearch, Milvus, dan Qdrant.
- **Endpoint model** 🤖: Mendukung llama.cpp dan layanan lain dengan endpoint chat OpenAI-compatible.
- **Embedding Hugging Face** 🧠: Memuat model SentenceTransformers dari Hugging Face secara lokal.
- **Antarmuka Streamlit** 🖥️: Menyediakan UI yang sederhana dan intuitif untuk interaksi pengguna.

## Instalasi 🛠️

Sebelum melanjutkan proses instalasi, pastikan Anda telah menginstal beberapa aplikasi berikut:

- **Python 3.12** atau lebih baru 🐍
- **Elasticsearch**:
  - Instal Elasticsearch sesuai dengan [panduan resmi](https://www.elastic.co/guide/en/elasticsearch/reference/current/install-elasticsearch.html).
  - Pastikan Elasticsearch sudah berjalan pada `http://localhost:9200`.
- **LLM endpoint**:
  - Siapkan server chat yang menyediakan API OpenAI-compatible, misalnya llama.cpp server.
  - Untuk llama.cpp, endpoint umumnya berbentuk `http://localhost:8080/v1`.
  - Jika endpoint memerlukan API key, set `TABRAG_API_KEY` di environment atau Streamlit secrets.
  - Contoh `.streamlit/secrets.toml` (file ini di-ignore Git): `TABRAG_API_KEY = "your-key"`.
- **Hugging Face**:
  - Model default adalah `google/embeddinggemma-2`; model ini mendukung embedding teks, gambar, audio, dan video.
  - Di halaman **Settings**, opsi `audio_config` dan `vision_config` dapat diaktifkan hanya jika modalitas tersebut dibutuhkan. Biarkan keduanya tidak dicentang untuk pemuatan teks saja.
  - Model diunduh dan dijalankan lokal pada mesin yang menjalankan TabRAG.

1. Clone repositori ini:

    ```bash
    git clone https://github.com/dzoel31/TabRAG.git
    cd TabRAG
    ```

2. Instal dependensi (memerlukan uv, bisa unduh dari [link ini](https://docs.astral.sh/uv/getting-started/installation/)):

    ```bash
    uv sync
    ```

## Penggunaan ▶️

1. Jalankan aplikasi Streamlit:

    ```bash
    streamlit run main.py
    ```

2. Buka browser dan akses `http://localhost:8501` untuk mulai menggunakan aplikasi.
3. Di **Settings**, isi Base URL endpoint dan model yang dilayani; pilih Hugging Face model ID untuk embedding.
4. Simpan pengaturan. Pengaturan non-rahasia disimpan di `src/data/settings.json` (folder ini di-ignore Git) dan dapat dihapus dari halaman Settings dengan **Reset Local Settings**.
5. Proses PDF, lalu pilih **Rebuild Vector Index** untuk membuat index bagi semua dokumen hasil parsing. Index baru dibangun terpisah dan menggantikan index aktif hanya jika proses berhasil.
6. Di **Knowledge Dashboard**, hapus file PDF, hasil parsing, atau dokumen dari vector store aktif melalui bagian pengelolaan data.

Jika model embedding diganti atau index berasal dari versi lama tanpa metadata, lakukan rebuild sebelum chat. Index lama tetap disimpan dan tidak dihapus otomatis.

## Kontribusi 🤝

Jika Anda ingin berkontribusi pada proyek ini, silakan ikuti langkah-langkah berikut:

1. Fork repositori ini.
2. Buat cabang fitur baru (`git checkout -b fitur-baru`).
3. Lakukan perubahan yang diinginkan.
4. Uji perubahan Anda.
5. Kirim permintaan tarik (pull request) ke repositori utama.

## Commit Convention

Follow this format for commit messages:

- **feat**: Add a new feature
- **fix**: Fix a bug
- **docs**: Documentation changes
- **ref**: Code refactoring that does not add features or fix bugs
- **test**: Add or improve tests
- **chore**: Minor changes (build, dependencies, etc.)

Examples:

- feat: add parser for DOCX files
- fix: fix error when uploading large PDF
- docs: update README for usage instructions

## Dalam Pengembangan 🏗️

- Testing.
- Dokumentasi.
- Mendukung lebih banyak format dokumen.
- Mendukung opsi konfigurasi tambahan untuk model LLM.
- Peningkatan UI/UX.
- Support untuk berbagai sistem operasi.

## Issue 🐞

Jika Anda menemukan bug atau memiliki saran untuk peningkatan, silakan buka [issue](https://github.com/dzoel31/TabRAG/issues).

## Acknowledgements

This project was developed as a personal initiative to implement the knowledge and skills I gained during my internship at Badan Pendidikan dan Pelatihan Keuangan, Kementerian Keuangan Republik Indonesia.

Special thanks to the Data Science team for their open collaboration, valuable insights, and guidance during our research sessions, your contributions deeply shaped this project.  
I am also sincerely grateful to my mentor, whose patience, support, and encouragement helped me grow both technically and professionally.

This project stands as a reflection of the collective learning, experiments, and challenges we faced during that journey.

---

**Status Proyek:** Ready for Use 🚦  
**Terakhir Diperbarui:** 7 Juli 2025 📅  
**Versi:** 0.1.0 🏷️

