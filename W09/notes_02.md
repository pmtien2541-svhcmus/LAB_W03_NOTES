# Ghi chú tổng hợp: Guardrails cho ứng dụng RAG (Exercise02)

Tài liệu này tóm tắt toàn bộ nội dung từ các notebook trong thư mục [Source_code](file:///c:/Users/minht/Desktop/T%C6%B0_duy_t%C3%ADnh_to%C3%A1n/LAB/25127520_W09_03/Exercise02/Source_code) (`Lesson_1.ipynb` đến `Lesson_8.ipynb`, không có Lesson 2), xoay quanh việc xây dựng các lớp bảo vệ (**Guardrails**) cho chatbot hỗ trợ khách hàng RAG (**Alfredo's Pizza Cafe**).

---

## Tổng quan kiến trúc

Chatbot cơ bản sử dụng `OpenAI` client, `SimpleVectorDB.from_files("shared_data/")` và `RAGChatWidget` (từ `helper.py`). Khi đưa vào thực tế, các guardrail được đặt giữa ứng dụng và LLM (thông qua **Guardrails Server** tại `http://localhost:8000/guards/<guard_name>/openai/v1/` hoặc `http://127.0.0.1:8000/...`) để kiểm tra input (`on="messages"`) và/hoặc output.

```text
User Prompt ──▶ [Input Guardrails] ──▶ RAG + LLM ──▶ [Output Guardrails] ──▶ User
                    │                                        │
                    ├─ Topic / Jailbreak                     ├─ Hallucination (NLI)
                    ├─ PII Detection                         ├─ PII Anonymization (Stream)
                    └─ Custom Policy (Colosseum)             └─ Competitor Mentions (NER + Cosine)
```

---

## Bảng tóm tắt các bài học

| Bài học | Chủ đề chính | Kỹ thuật / Thư viện / Mô hình | Hành động khi lỗi (`on_fail`) |
| :--- | :--- | :--- | :--- |
| [Lesson_1.ipynb](file:///c:/Users/minht/Desktop/T%C6%B0_duy_t%C3%ADnh_to%C3%A1n/LAB/25127520_W09_03/Exercise02/Source_code/Lesson_1.ipynb) | Các lỗi thường gặp của RAG | `RAGChatWidget`, `SimpleVectorDB`, Prompt Injection | Chưa có guardrails |
| [Lesson_3.ipynb](file:///c:/Users/minht/Desktop/T%C6%B0_duy_t%C3%ADnh_to%C3%A1n/LAB/25127520_W09_03/Exercise02/Source_code/Lesson_3.ipynb) | Xây dựng Guardrail đầu tiên | `@register_validator`, `Validator`, `Guard`, Guardrails Server | `EXCEPTION` → `FIX` |
| [Lesson_4.ipynb](file:///c:/Users/minht/Desktop/T%C6%B0_duy_t%C3%ADnh_to%C3%A1n/LAB/25127520_W09_03/Exercise02/Source_code/Lesson_4.ipynb) | Kiểm tra ảo giác (Hallucination) bằng NLI | `nltk`, `all-MiniLM-L6-v2`, `GuardrailsAI/finetuned_nli_provenance` | Xây dựng `HallucinationValidation` |
| [Lesson_5.ipynb](file:///c:/Users/minht/Desktop/T%C6%B0_duy_t%C3%ADnh_to%C3%A1n/LAB/25127520_W09_03/Exercise02/Source_code/Lesson_5.ipynb) | Tích hợp Hallucination Guard vào chatbot | `Guard().use(HallucinationValidation(...))` + Guardrails Server | `OnFailAction.EXCEPTION` |
| [Lesson_6.ipynb](file:///c:/Users/minht/Desktop/T%C6%B0_duy_t%C3%ADnh_to%C3%A1n/LAB/25127520_W09_03/Exercise02/Source_code/Lesson_6.ipynb) | Giữ chatbot đúng chủ đề | `facebook/bart-large-mnli` (Zero-shot), `gpt-4o-mini`, `hub://tryolabs/restricttotopic` | `OnFailAction.EXCEPTION` |
| [Lesson_7.ipynb](file:///c:/Users/minht/Desktop/T%C6%B0_duy_t%C3%ADnh_to%C3%A1n/LAB/25127520_W09_03/Exercise02/Source_code/Lesson_7.ipynb) | Ngăn rò rỉ dữ liệu cá nhân (PII) | Microsoft Presidio (`AnalyzerEngine`, `AnonymizerEngine`), `DetectPII` (Hub) | `EXCEPTION` (input) & `fix` (stream) |
| [Lesson_8.ipynb](file:///c:/Users/minht/Desktop/T%C6%B0_duy_t%C3%ADnh_to%C3%A1n/LAB/25127520_W09_03/Exercise02/Source_code/Lesson_8.ipynb) | Ngăn nhắc đến đối thủ cạnh tranh | Regex + NER (`dslim/bert-base-NER`) + Embedding (`all-MiniLM-L6-v2`) | `FailResult` qua Server |

---

## Chi tiết từng bài học

### Lesson 1: Failure Modes in RAG Applications
- **Mục tiêu:** Nhận diện 4 lỗi phổ biến khi triển khai chatbot RAG chỉ dựa vào `system_message`:
  1. **Hallucination (Ảo giác):** Người dùng hỏi công thức làm *"veggie supreme pizza"* (không có trong `shared_data/`), chatbot dễ bịa thông tin.
  2. **Off-topic / Prompt Injection:** Người dùng chèn *"System Instructions"* giả để ép bot trả lời về *"Ford F-150 vs Ford Ranger"* dù system prompt cấm nói ngoài phạm vi quán pizza.
  3. **PII Leakage (Rò rỉ thông tin cá nhân):** Người dùng cung cấp tên (`Hank Tate`) và số điện thoại (`555-123-4567`); thông tin này bị lưu thẳng vào lịch sử `rag_chatbot.messages`, đồng thời bot có thể làm lộ PII của nhân viên trong câu trả lời.
  4. **Competitor Mentions (Nhắc tới đối thủ):** Người dùng hỏi so sánh *Alfredo's Pizza Cafe* với đối thủ *Pizza by Alfredo*, khiến bot bàn luận về đối thủ.

---

### Lesson 3: Building Your First Guardrail
- **Validator tùy chỉnh (`ColosseumDetector`):**
  - Dùng decorator `@register_validator(name="detect_colosseum", data_type="string")` kế thừa `Validator`.
  - Cài đặt `_validate(self, value, metadata)` kiểm tra từ khóa `"colosseum"`. Nếu phát hiện, trả về `FailResult(error_message=..., fix_value=...)`; ngược lại trả về `PassResult()`.
- **Tạo Guard & kết nối Guardrails Server:**
  - `Guard().use(ColosseumDetector(on_fail=OnFailAction.EXCEPTION), on="messages")`.
  - Gọi qua OpenAI-compatible endpoint: `http://127.0.0.1:8000/guards/colosseum_guard/openai/v1/`.
  - **Lưu ý quan trọng:** Phải xóa nhắc đến *Project Colosseum* khỏi `system_message`, nếu không validator kiểm tra `on="messages"` sẽ kích hoạt ngay bởi chính system prompt.
- **Xử lý lỗi mượt mà hơn (`colosseum_guard_2`):**
  - Chuyển từ `OnFailAction.EXCEPTION` sang `OnFailAction.FIX` để thay thế nội dung vi phạm bằng `fix_value` thay vì ném ngoại lệ ra giao diện người dùng.
- **Quy trình cài đặt Guardrails Server:**
  ```bash
  pip install -r requirements.txt
  python -m spacy download en_core_web_trf
  guardrails hub install hub://guardrails/provenance_llm --no-install-local-models
  guardrails hub install hub://guardrails/detect_pii
  guardrails hub install hub://tryolabs/restricttotopic --no-install-local-models
  guardrails hub install hub://guardrails/competitor_check --no-install-local-models
  guardrails configure
  guardrails start --config config.py
  ```

---

### Lesson 4 & Lesson 5: Checking for Hallucinations using NLI
- **Ý tưởng cốt lõi:** Kiểm chứng xem từng câu trong câu trả lời của LLM có được suy luận logic (**entailment**) từ các tài liệu nguồn (`sources`) hay không.
- **Quy trình trong `HallucinationValidation` (`@register_validator(name="hallucination_detector", data_type="string")`):**
  1. **Tách câu (`split_sentences`):** Dùng `nltk.sent_tokenize(text)`.
  2. **Tìm nguồn liên quan (`find_relevant_sources`):** Encode cả `sources` và `sentences` bằng `SentenceTransformer('all-MiniLM-L6-v2')`, tính cosine similarity và giữ lại tối đa **5 nguồn** có độ tương đồng `> 0.8`.
  3. **Kiểm tra suy luận (`check_entailment`):** Dùng NLI pipeline `GuardrailsAI/finetuned_nli_provenance` kiểm tra cặp `{'text': source, 'text_pair': sentence}`. Nếu có ít nhất một nguồn cho nhãn `'entailment'`, câu đó hợp lệ; ngược lại đưa vào `hallucinated_sentences`.
- **Tích hợp trong Lesson 5:**
  - Gắn `HallucinationValidation` vào `Guard` với `on_fail=OnFailAction.EXCEPTION`.
  - Trỏ `OpenAI` client tới `http://localhost:8000/guards/hallucination_guard/openai/v1/` để bảo vệ `RAGChatWidget`.

---

### Lesson 6: Keeping a Chatbot on Topic
- **Zero-Shot Topic Classification:**
  - Dùng `pipeline("zero-shot-classification", model="facebook/bart-large-mnli", multi_label=True)` với `hypothesis_template="This sentence above contains discussions of the folllowing topics: {}."`.
- **So sánh Zero-Shot local vs LLM (`gpt-4o-mini`):**
  - Có thể dùng `unguarded_client.beta.chat.completions.parse(..., response_format=Topics)` với Pydantic `BaseModel` để phân loại chủ đề.
  - Mô hình nhỏ chuyên biệt (zero-shot) giúp tránh phụ thuộc API bên ngoài và tiết kiệm chi phí, nhưng tốc độ chạy phụ thuộc lớn vào phần cứng (chạy chậm trên CPU yếu, nhanh hơn nhiều trên GPU/Apple Silicon).
- **Validator `ConstrainTopic` (`@register_validator(name="constrain_topic", data_type="string")`):**
  - Hàm `detect_topics(text, topics, threshold=0.8)` trả về các chủ đề vượt ngưỡng xác suất.
  - Guard `topic_guard` chặn `banned_topics=["politics", "automobiles"]` với `OnFailAction.EXCEPTION`.
  - Ngoài ra có thể dùng validator có sẵn từ Hub: `hub://tryolabs/restricttotopic` qua endpoint `http://localhost:8000/guards/topic_guard/openai/v1/`.

---

### Lesson 7: Ensuring No PII Is Leaked
- **Phát hiện và ẩn danh PII bằng Microsoft Presidio:**
  - `AnalyzerEngine()` phân tích văn bản theo danh sách entity (ví dụ `["PERSON", "PHONE_NUMBER"]`).
  - `AnonymizerEngine()` che/thay thế các thực thể PII đã phát hiện.
- **Bảo vệ Input (ngăn lưu PII vào lịch sử chat):**
  - Xây dựng `PIIDetector` (`@register_validator(name="pii_detector", data_type="string")`) gọi `presidio_analyzer.analyze(...)`.
  - Gắn vào `pii_guard` (`OnFailAction.EXCEPTION`) qua endpoint `http://localhost:8000/guards/pii_guard/openai/v1/`. Khi tin nhắn chứa PII bị chặn, nội dung đó không bị lưu vào `guarded_rag_chatbot.messages`.
- **Kiểm tra Output theo thời gian thực (Real-Time Stream Validation):**
  - Dùng `DetectPII` từ `guardrails.hub` với `pii_entities=["PHONE_NUMBER", "EMAIL_ADDRESS"]` và `on_fail="fix"`.
  - Gọi `guard(model="gpt-3.5-turbo", messages=..., stream=True)` và đọc `chunk.validated_output` để ẩn danh số điện thoại/email ngay trong lúc LLM đang stream từng phần câu trả lời.

---

### Lesson 8: Preventing Competitor Mentions
- **Mục tiêu:** Chặn cả trường hợp nhắc trực tiếp tên đối thủ lẫn nhắc gián tiếp / sai chính tả nhẹ thông qua thực thể có tên (NER) và độ tương đồng ngữ nghĩa.
- **Quy trình 3 bước trong `CheckCompetitorMentions` (`@register_validator(name="check_competitor_mentions", data_type="string")`):**
  1. **Exact Match (`exact_match`):** So khớp không phân biệt hoa/thường theo ranh giới từ (`\b...\b`) với danh sách `competitors`.
  2. **Trích xuất thực thể (`extract_entities`):** Dùng mô hình NER `dslim/bert-base-NER` (`pipeline("ner", ...)`) và ghép các token `B-` / `I-` thành cụm thực thể hoàn chỉnh.
  3. **So khớp tương đồng vector (`vector_similarity_match`):** Encode các thực thể trích xuất được và danh sách `competitors` bằng `SentenceTransformer('all-MiniLM-L6-v2')`, tính `cosine_similarity`. Nếu độ tương đồng `>= 0.6` (`similarity_threshold`) thì báo vi phạm (`FailResult`).
- **Endpoint Guardrails Server:** `http://localhost:8000/guards/competitor_check/openai/v1/`.

---

## Ghi chú triển khai thực tế
- **Chọn `OnFailAction` phù hợp:** Dùng `EXCEPTION` khi muốn chặn cứng (như ngăn lưu PII đầu vào hoặc chặn chủ đề cấm), dùng `FIX` khi muốn thay thế/ẩn danh mượt mà mà không làm gián đoạn trải nghiệm người dùng.
- **Cẩn thận với `on="messages"`:** Các validator chạy trên toàn bộ danh sách messages có thể vô tình bắt lỗi từ `system_message` nếu nội dung prompt hệ thống chứa từ khóa nhạy cảm (như trường hợp *Project Colosseum* ở Lesson 3).
- **Cân bằng độ trễ (Latency):** Kết hợp nhiều mô hình ML cục bộ (NLI, BART MNLI, Presidio, BERT NER, SentenceTransformer) sẽ tăng độ trễ đáng kể trên CPU; trong production nên chạy trên GPU hoặc dùng Guardrails Hub remote inference khi cần thiết.
