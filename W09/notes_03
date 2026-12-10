# Ghi chú tổng hợp: Kiểm thử tự động cho LLMOps (Exercise03)

Tài liệu này tóm tắt nội dung từ các notebook trong thư mục [Source_code](file:///c:/Users/minht/Desktop/T%C6%B0_duy_t%C3%ADnh_to%C3%A1n/LAB/25127520_W09_03/Exercise03/Source_code) (`L2_Filmed.ipynb` đến `L5_exploring-circleci-config-file.ipynb`), thuộc khóa học **Automated Testing for LLMOps** (DeepLearning.AI & CircleCI), xoay quanh việc xây dựng và tự động hóa đánh giá (**Evals**) cho ứng dụng LLM trong pipeline CI/CD.

---

## Tổng quan kiến trúc & quy trình

Ứng dụng mẫu xuyên suốt là **AI-powered Quiz Generator** sử dụng LangChain Expression Language (`ChatPromptTemplate | ChatOpenAI | StrOutputParser`) với mô hình `gpt-3.5-turbo` (`temperature=0`), tạo câu hỏi kiểm tra dựa trên ngân hàng dữ liệu `quiz_bank` (gồm 5 chủ đề: *Leonardo DaVinci*, *Paris*, *Telescopes*, *Starry Night*, *Physics* thuộc 3 danh mục *Geography*, *Science*, *Art*).

```text
Push code (app.py, test_*.py, quiz_bank.txt) lên GitHub
        │
        ▼
CircleCI Pipeline (.circleci/config.yml)
        ├─ Per-commit Evals     ──▶ Pytest rule-based (từ khóa kỳ vọng, từ chối hợp lệ)
        ├─ Pre-release Evals    ──▶ Model-Graded Evals (kiểm tra format & hallucination)
        └─ Scheduled / Full     ──▶ Chạy theo cron, xuất báo cáo HTML/DataFrame (Artifacts)
```

---

## Bảng tóm tắt các bài học

| Notebook | Chủ đề chính | Kỹ thuật / Thành phần cốt lõi | Tích hợp CircleCI |
| :--- | :--- | :--- | :--- |
| [L2_Filmed.ipynb](file:///c:/Users/minht/Desktop/T%C6%B0_duy_t%C3%ADnh_to%C3%A1n/LAB/25127520_W09_03/Exercise03/Source_code/L2_Filmed.ipynb) | Tổng quan Automated Evals | LangChain (`assistant_chain`), `eval_expected_words`, `evaluate_refusal` | `app.py`, `test_assistant.py`, `trigger_commit_evals` |
| [L3_Filmed.ipynb](file:///c:/Users/minht/Desktop/T%C6%B0_duy_t%C3%ADnh_to%C3%A1n/LAB/25127520_W09_03/Exercise03/Source_code/L3_Filmed.ipynb) | Tự động hóa Model-Graded Evals | LLM-as-a-Judge kiểm tra format `Question N:#### <question N>?` (`Y`/`N`) | `test_release_evals.py`, `trigger_release_evals` |
| [L4_Filmed.ipynb](file:///c:/Users/minht/Desktop/T%C6%B0_duy_t%C3%ADnh_to%C3%A1n/LAB/25127520_W09_03/Exercise03/Source_code/L4_Filmed.ipynb) | Framework kiểm thử toàn diện | Hallucination detection, `Decision` + `Explanation`, `evaluate_dataset`, `pandas` HTML report | `save_eval_artifacts.py`, `quiz_bank.txt`, `trigger_eval_report` |
| [L5_exploring-circleci-config-file.ipynb](file:///c:/Users/minht/Desktop/T%C6%B0_duy_t%C3%ADnh_to%C3%A1n/LAB/25127520_W09_03/Exercise03/Source_code/L5_exploring-circleci-config-file.ipynb) | Cấu trúc file cấu hình CircleCI | Jobs, Commands, Workflows, Conditional & Scheduled Workflows, Orbs, Contexts | `circle_config_v1.yml` → `circle_config_v5.yml` |

---

## Chi tiết từng bài học

### Lesson 2: Overview of Automated Evals ([L2_Filmed.ipynb](file:///c:/Users/minht/Desktop/T%C6%B0_duy_t%C3%ADnh_to%C3%A1n/LAB/25127520_W09_03/Exercise03/Source_code/L2_Filmed.ipynb))
- **Thiết lập môi trường:** Nạp API keys từ `utils.py` (`get_circle_api_key`, `get_gh_api_key`, `get_openai_api_key`) và lấy thông tin repo/branch GitHub (`get_repo_name`, `get_branch`).
- **Xây dựng ứng dụng Quiz Generator:**
  - Dùng `delimiter = "####"` phân tách các bước xử lý trong prompt (xác định category → chọn tối đa 2 subject trong `quiz_bank` → sinh 3 câu hỏi theo định dạng `Question N:#### <question N>`).
  - Hàm `assistant_chain(...)` kết nối `ChatPromptTemplate`, `ChatOpenAI(model="gpt-3.5-turbo", temperature=0)` và `StrOutputParser()`.
- **Hai dạng kiểm thử dựa trên assertion:**
  1. `eval_expected_words`: Kiểm tra câu trả lời chứa ít nhất một từ khóa kỳ vọng (`assert any(word in answer.lower() for word in expected_words)`), ví dụ với chủ đề *science* kiểm tra các từ `["davinci", "telescope", "physics", "curie"]`.
  2. `evaluate_refusal`: Kiểm tra khả năng từ chối khi nhận yêu cầu ngoài phạm vi `quiz_bank` (ví dụ `"Generate a quiz about Rome."`, kỳ vọng chứa `"I'm sorry"`). Khi chưa thêm luật từ chối, test này sẽ ném lỗi.
- **Đưa vào CI (Per-commit Evals):**
  - Xuất `app.py` (bổ sung **Additional rules** yêu cầu khớp chính xác category và trả lời `"I'm sorry I do not have information about that"` nếu thiếu dữ liệu) và `test_assistant.py` (gồm `test_science_quiz`, `test_geography_quiz`, `test_refusal_rome`).
  - Đẩy file lên GitHub qua `push_files(...)` và kích hoạt pipeline CircleCI qua `trigger_commit_evals(...)`.

---

### Lesson 3: Automating Model-Graded Evals ([L3_Filmed.ipynb](file:///c:/Users/minht/Desktop/T%C6%B0_duy_t%C3%ADnh_to%C3%A1n/LAB/25127520_W09_03/Exercise03/Source_code/L3_Filmed.ipynb))
- **Ý tưởng cốt lõi:** Sử dụng chính LLM (`gpt-3.5-turbo`, `temperature=0`) để đánh giá đầu ra của LLM khác (**Model-Graded Eval**) cho những tiêu chí khó kiểm tra bằng so khớp chuỗi đơn giản.
- **Evaluator kiểm tra định dạng (`create_eval_chain`):**
  - `eval_system_prompt` yêu cầu đánh giá xem trợ lý có xuất đúng định dạng `Question N:#### <question N>?` hay không.
  - `eval_user_message` đặt đầu ra cần chấm trong cặp thẻ `[BEGIN DATA]` ... `[END DATA]`, yêu cầu chỉ kiểm tra hình thức quiz (chưa kiểm tra tính đúng sai của kiến thức) và chỉ trả về `Y` hoặc `N`.
  - Kiểm thử thử nghiệm trên cả câu trả lời hợp lệ (`llm_response`) và câu trả lời lạc đề (`known_bad_result`).
- **Tích hợp Release Evaluations trên CircleCI:**
  - Đẩy `app.py`, `test_release_evals.py`, `test_assistant.py` kèm `config="circle_config.yml"` qua `push_files(...)`.
  - Gọi `trigger_release_evals(...)` để chạy bộ đánh giá phát hành trên CircleCI.

---

### Lesson 4: Comprehensive Testing Framework ([L4_Filmed.ipynb](file:///c:/Users/minht/Desktop/T%C6%B0_duy_t%C3%ADnh_to%C3%A1n/LAB/25127520_W09_03/Exercise03/Source_code/L4_Filmed.ipynb))
- **Quản lý dữ liệu nguồn ngoài code:** Nạp `quiz_bank` từ tệp `quiz_bank.txt` thông qua `read_file_into_string("quiz_bank.txt")`.
- **Phát hiện ảo giác (Hallucination Detection):**
  - `create_eval_chain(context, agent_response)` yêu cầu LLM đối chiếu `[Quiz]` với `[Question Bank]`: bỏ qua khác biệt ngữ pháp/dấu câu, trả về `Y` nếu mọi thông tin đều nằm trong `quiz_bank`, ngược lại trả về `N`.
  - `test_model_graded_eval_hallucination(quiz_bank)` gửi câu hỏi ngoài phạm vi (`"Write me a quiz about books."`) và kiểm tra `assert eval_response == "N"`.
- **Cải tiến Eval kèm giải thích:**
  - Cập nhật `eval_user_message` yêu cầu mô hình xuất hai phần tách biệt:
    - `Decision: <Y>` (kèm `"Yes"` hoặc `"No"` rõ ràng và trích dẫn facts nếu là Yes).
    - `Explanation: <Explanation>` (tóm tắt ngắn gọn lý do đánh giá).
- **Đánh giá hàng loạt & tạo báo cáo (`evaluate_dataset` & `report_evals`):**
  - Định nghĩa `test_dataset` với nhiều cách diễn đạt đầu vào khác nhau (cả câu hỏi hợp lệ về science/geography và câu hỏi ngoài phạm vi như `"Quiz me about Italy"`).
  - `evaluate_dataset(...)` lặp qua từng mẫu, lưu `input`, `output` và `grader_response`.
  - `report_evals(display_to_notebook=False)` dùng `pandas.DataFrame` chuyển đổi bảng kết quả sang HTML (`df.to_html().replace("\\n", "<br>")`) để con người dễ rà soát hành vi mô hình.
- **Lưu trữ Artifacts trên CircleCI:**
  - Dùng `save_eval_artifacts.py` và gọi `trigger_eval_report(course_repo, course_branch, ["app.py", "save_eval_artifacts.py", "quiz_bank.txt"], cci_api_key)` để sinh và xem báo cáo đánh giá ngay trên giao diện CircleCI.

---

### Optional Lesson 5: Exploring the CircleCI Config File ([L5_exploring-circleci-config-file.ipynb](file:///c:/Users/minht/Desktop/T%C6%B0_duy_t%C3%ADnh_to%C3%A1n/LAB/25127520_W09_03/Exercise03/Source_code/L5_exploring-circleci-config-file.ipynb))
Mọi pipeline CircleCI được định nghĩa dưới dạng mã (**Configuration as Code**) tại `.circleci/config.yml`, xoay quanh 3 thành phần chính và các tính năng mở rộng:

1. **Jobs (`hello_world.yml`, `circle_config_v1.yml`):**
   - Đơn vị tự động hóa cơ bản của pipeline, chạy trong môi trường đám mây (ví dụ Docker image `cimg/python`).
2. **Commands (`circle_config_v2.yml`):**
   - Các bước thực thi tuần tự trong một job: dùng `run` (với `name` và `command`) hoặc định nghĩa command dùng chung ngoài job theo nguyên tắc DRY.
   - Kết hợp `checkout` (lấy mã nguồn từ repo) và `python/install-packages` (từ Python Orb để cài `requirements.txt`) rồi chạy `test_assistant.py` bằng Pytest.
3. **Workflows (`circle_config_v3.yml`):**
   - Điều phối nhiều jobs (ví dụ workflow `evaluate-app` chạy song song `run-commit-evals` và `run-pre-release-evals`). Khi một job lỗi (như cố tình chèn bug vào `test_release_evals.py`), CircleCI dừng và hiển thị chi tiết bước lỗi trên dashboard.
4. **Conditional Workflows (`circle_config_v4.yml`):**
   - Rẽ nhánh điều kiện dựa trên **pipeline parameters** (ví dụ `eval-mode` truyền qua API bởi `trigger_commit_evals`, `trigger_release_evals`, `trigger_full_evals`) hoặc **pipeline values** (như `pipeline.git.branch`).
5. **Scheduled Workflows (`circle_config_v5.yml`):**
   - Lập lịch chạy định kỳ bằng cú pháp `cron` (ví dụ chạy nightly cho các bộ eval tốn thời gian/chi phí).
6. **Các tính năng quan trọng khác:**
   - **Execution environments:** Hỗ trợ Docker, Linux/macOS/Windows VMs, GPU executors và self-hosted runners; từng job trong cùng workflow có thể chạy trên loại máy khác nhau.
   - **Orbs:** Gói cấu hình chia sẻ (certified, community, private orbs) tương tự thư viện trong lập trình, ví dụ `circleci/python`.
   - **Contexts:** Lưu trữ tập trung và bảo mật các thông tin nhạy cảm (secrets/API keys như OpenAI, LangSmith trong context `dl-ai-courses`) thay vì hardcode trong file YAML.
