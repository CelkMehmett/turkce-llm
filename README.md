[[GitHub Repo](https://img.shields.io/badge/GitHub-Repo-blue?logo=github)](https://github.com/CelkMehmett/turkce-llm)
# Mini Türkçe LLM Eğitimi: alma-t5-small Fine-Tuning

**%100 Türkçe instruction-style verilerle** `cengiler/alma-t5-small` modelini ince ayar (fine-tune) yapma ve değerlendirme pipeline'ı.

## Özellikler

- Türkçe instruction-response veri setlerini otomatik çekme ve normalize etme  
- Temizleme / filtreleme / deduplikasyon / shuffle  
- Seq2SeqTrainer ile fine-tuning (validation split, early stopping)  
- BLEU ve chrF ile otomatik değerlendirme  
- Lokal `minitr.csv` desteği (custom Türkçe örnekler)

## Gereksinimler

```bash
python >=3.10
```

Python paketleri:

- torch  
- transformers  
- datasets  
- evaluate  
- pandas  
- tqdm  

## Kurulum

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Dosyalar

- `train_alma_t5_tr.py`: Eğitim ve değerlendirme pipeline’ı.  
- `requirements.txt`: Gerekli bağımlılıklar.  
- `.gitignore`: Gereksiz artefaktları dışlayan ayarlar.  

## Kullanım

### 1. Eğitim

```bash
python train_alma_t5_tr.py --mode train \
  --output_dir ./alma_t5_tr_finetuned \
  --model_name_or_path cengiler/alma-t5-small \
  --per_device_train_batch_size 8 \
  --num_train_epochs 3 \
  --learning_rate 5e-5
```

### 2. Değerlendirme

(Eğitilmiş model üzerinde)

```bash
python train_alma_t5_tr.py --mode eval \
  --output_dir ./alma_t5_tr_finetuned \
  --model_name_or_path ./alma_t5_tr_finetuned
```

## Örnek Veri Kaynakları

- `TFLai/Turkish-Alpaca`  
- `cenfis/alpaca-turkish-combined`  
- `matrixportal/turkish-instructions`  
- `tolgadev/turkish_73k_instruct_extended`  
- `beratcmn/instruction-turkish-poems`  
- `umarigan/openhermes_tr`  
- Yerel `minitr.csv` (isteğe bağlı, `instruction,response` formatında)

## Model Kullanımı (inference)

```python
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

tokenizer = AutoTokenizer.from_pretrained("./alma_t5_tr_finetuned")
model = AutoModelForSeq2SeqLM.from_pretrained("./alma_t5_tr_finetuned")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

input_text = "Bugünkü hava durumu nedir?"
inputs = tokenizer(input_text, return_tensors="pt", truncation=True, padding=True, max_length=128).to(device)
outputs = model.generate(**inputs, max_length=128, num_beams=3)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

## İpuçları

- `⚠️ Bu repo yalnızca modelin eğitim sürecini ve kodlarını içerir. Model ağırlıkları dosya boyutu nedeniyle dahil edilmemiştir.
- Validation split ve early stopping ile overfitting’i kontrol altında tut.  
- Few-shot prompt şablonlarıyla production’da daha stabil çıktı alabilirsin.

## Katkıda Bulunma

Fork yap, değişikliklerini commit et ve pull request gönder. Yeni Türkçe görev türleri veya metric’ler çok değerlidir.

## Lisans

İstediğin lisansı ekleyebilirsin (örneğin MIT).

## İletişim / Referans

Bu projeyi geliştiren: Mehmet Çelik. Türkçe LLM ve instruction tuning deneyimleri için takip et.
