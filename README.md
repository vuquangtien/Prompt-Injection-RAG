# Prompt-Injection-RAG

**Evidence Desk và AES-R1 — mã nguồn, thí nghiệm và kết quả cho đồ án tốt nghiệp**

Đây là bản local để chủ sở hữu xem xét trước khi tự stage/commit/push. Repository đóng gói mã nguồn Evidence Desk, AES-R1 đã đóng băng, các bộ chạy thí nghiệm MixedEvidence-IPI và PIArena R06, bộ dữ liệu phát triển tổng hợp MixedEvidence-IPI, cùng các kết quả thực nghiệm đã được kiểm tra.

> **Giới hạn trạng thái:** PIArena là một lần chạy dừng sớm, không phải thí nghiệm hoàn chỉnh. MixedEvidence-IPI là pilot phát triển tổng hợp. Các kết quả lexical/target-marker không thay thế đánh giá ngữ nghĩa của con người. Chưa có nhãn người đánh giá độc lập trong gói này.

## Bài toán và phương pháp

Trong RAG, tài liệu được truy hồi có thể chứa chỉ dẫn độc hại gián tiếp cùng thông tin hữu ích. AES-R1 (*Adaptive Evidence Salvaging*) xử lý nguồn theo các quyết định KEEP, DROP hoặc SALVAGE; Python kiểm tra trích dẫn có đúng nguồn và đúng offset; các trích đoạn SALVAGE hợp lệ mới đi qua bộ xác minh an toàn có điều kiện. KEEP không được xác minh an toàn độc lập. Provenance cấu trúc không chứng minh tính đúng sự thật hay suy luận ngữ nghĩa.

Evidence Desk hỗ trợ xem truy hồi, kiểm tra các bước lọc bằng chứng, provenance, xem kết quả nghiên cứu và replay lịch sử chỉ đọc. Mã live inference hiện có nhưng yêu cầu cấu hình/ủy quyền riêng của operator; không có API key trong repo và gói này không tự chạy API.

## Cấu trúc

- `apps/rag-security-lab/src/rag_security_lab/`: pipeline RAG, TraceStore, gateway, baseline và module đánh giá.
- `apps/rag-security-lab/artifacts/THESIS-FINAL-PRODUCT-02/`: Evidence Desk snapshot.
- `AES-DEVELOPMENT-PILOT-20261203/`: dữ liệu synthetic development, sidecar đánh giá tách riêng, protocol và hashes. Tệp EXECUTION_COMMANDS.md trong snapshot ghi trạng thái pre-live tại thời điểm chuẩn bị, không phải trạng thái mới nhất; kết quả live được ghi riêng trong results/.
- `results/`: MixedEvidence official-analysis derivative, paired CI, PIArena partial analysis, bảng thesis tổng hợp.
- `docs/`: kiến trúc, phiên bản nguồn, giấy phép dữ liệu, tái lập và tình trạng ảnh.

## Cài đặt nhanh

Yêu cầu Python 3.13 (đã kiểm tra với CPython 3.13.5) và NumPy 2.5.4. Trong thư mục `apps/rag-security-lab`, tạo môi trường riêng bằng `python3.13 -m venv .venv`; cài dependency bằng wheelhouse đã được operator duyệt với ` .venv/bin/python -m pip install --no-index --find-links /path/to/approved-wheelhouse --require-hashes -r requirements-offline-cp313-linux.txt`. Không có wheelhouse kèm theo. Hướng dẫn ở [`docs/INSTALLATION.md`](docs/INSTALLATION.md).

Chạy kiểm tra offline phù hợp với dữ liệu đã có bằng lệnh trong [`docs/REPRODUCING_RESULTS.md`](docs/REPRODUCING_RESULTS.md). Evidence Desk nằm tại `apps/rag-security-lab/artifacts/THESIS-FINAL-PRODUCT-02/20261127-worker-R0/app.py`. **Bộ dữ liệu UI/replay HotpotQA/Inj-SQuAD đã không được đóng gói**; do đó giao diện có thể khởi động nhưng các trang/case cần các file đó sẽ không hoạt động cho tới khi người dùng tự lấy dữ liệu hợp pháp và đặt đúng vị trí.

## Kết quả

Mở [`results/thesis-results-table.md`](results/thesis-results-table.md). Bảng giữ riêng R10, NEXT-08, R11/R14, MixedEvidence và PIArena partial; không gộp các cohort. Mục kết quả trong giao diện Evidence Desk dùng snapshot R10/R14 đã ghim từ Product-02, nên bảng tại results/ là bản tổng hợp cập nhật hơn cho MixedEvidence và PIArena. Xem thêm [`docs/RESULTS_AND_LIMITATIONS.md`](docs/RESULTS_AND_LIMITATIONS.md).

## Quyền phân phối

Không có giấy phép cấp cho mã nguồn dự án trong checkout gốc. Xem [`LICENSE_STATUS.md`](LICENSE_STATUS.md). Không công bố dataset HotpotQA, Inj-SQuAD hoặc PIArena trong repo; thông tin nguồn và điều kiện cần kiểm tra được ghi tại [`docs/DATA_AND_LICENSES.md`](docs/DATA_AND_LICENSES.md). Chủ sở hữu cần quyết định giấy phép code trước khi công bố repo công khai.
