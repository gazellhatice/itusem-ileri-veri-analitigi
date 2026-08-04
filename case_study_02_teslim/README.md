# Case Study 02 — Enerji Perakende Veri Analizi

Amasya iline ait 3 ilçenin (Hamamözü, Gümüşhacıköy, Göynücek) elektrik tüketim ve tahsilat verileri üzerinde tanımlayıcı istatistik, görselleştirme ve veri hikâyesi çalışması.

**Eğitim:** Ahmet Çalık Vakfı İleri Veri Analitiği  
**Kaynak:** Çalık Enerji — Yapay Zeka ve Model Mühendisliği Ekibi

## Veri seti

| Sayfa | Açıklama |
|-------|----------|
| Tahsilat | Ödeme kayıtları |
| Tahsilat 1 | Fatura bazlı ödeme zamanlaması |
| Tahakkuk | Hamamözü tüketim (kWh) |
| Tahakkuk 1 | Gümüşhacıköy tüketim (kWh) |
| Tahakkuk 2 | Göynücek tüketim (kWh) |

Kaynak dosya: `data/elektrik_veri.xlsx`  
Hızlı tekrar çalıştırma için parquet önbellek: `data/parquet/` (notebook’lar varsa buradan okur).

### Veri dosyası neden GitHub’da yok?

`elektrik_veri.xlsx` yaklaşık **136 MB** boyutundadır. GitHub’un tek dosya limiti **100 MB** olduğu için bu dosya repository’ye yüklenememektedir (`GH001: Large files detected`).

- Analiz notebook’ları, çıktılar (`outputs/figures`) ve kodlar repo’da mevcuttur.
- Ham veri dosyası yerelde `data/elektrik_veri.xlsx` yoluna konularak notebook’lar çalıştırılabilir.
- İstenirse veri ayrıca (Google Drive / eğitmen kanalı vb.) paylaşılabilir.

## Kurulum

Anaconda önerilir (bu ortamda test edildi):

```bash
pip install -r requirements.txt
```

İlk kurulumda Excel → parquet dönüşümü (bir kez, hız için):

```bash
python scripts/excel_to_parquet.py
```

Tüm analiz + figürleri tek seferde üretmek için:

```bash
python scripts/run_analysis.py
```

## Notebook’lar

| Dosya | İçerik |
|-------|--------|
| `notebooks/notebook_01_veri_kesfi.ipynb` | Yükleme, info/describe, müşteri sayısı, birleştirme, kWh kalite, hesap sınıfı istatistikleri |
| `notebooks/notebook_02_gorsellestirme.ipynb` | Subplotlar, mevsimsel trend, tahsilat bar, ödeme pastası, histogram/box plot |
| `notebooks/notebook_03_veri_hikayesi.ipynb` | İlçe karşılaştırma, müşteri segmentasyonu, tahsilat risk analizi + iş önerileri |

Notebook’lar çıktılarıyla birlikte kaydedilmiştir. Yeniden çalıştırmak için Jupyter’da kernel olarak **Python (Anaconda3)** seçin.

```bash
cd notebooks
jupyter notebook
```

## Repo yapısı

```
case_study_02/
├── README.md
├── requirements.txt
├── data/
│   ├── elektrik_veri.xlsx
│   └── parquet/
├── notebooks/
│   ├── notebook_01_veri_kesfi.ipynb
│   ├── notebook_02_gorsellestirme.ipynb
│   └── notebook_03_veri_hikayesi.ipynb
├── outputs/
│   └── figures/
└── scripts/
    └── build_notebooks.py
```

## Notlar

- Negatif `kWh` değerleri düzeltme/mahsup kaynaklı olabilir; ortalama ve modellemelerde ayrı ele alınmalıdır.
- `Tahsilat 1` içinde kısmi ödemeler nedeniyle bir kayıt hem zamanında hem geç ödeme işareti taşıyabilir.
