# Báo cáo Lab Day 17 — Agent Knowledge Base

**Họ tên:** Trần Quốc Đông · **MSSV:** 2A202603643 · **Provider / model:** `LLM_PROVIDER=openai`, `MODEL_STRONG=gemini-3.5-flash-lite`, `MODEL_FAST=gemini-3.1-flash-lite-preview`

## 0. Đọc repo (mục 0.1)

1. **Tính công bằng & cộng token đa luồng (`kb/llm.py`):** Mọi hệ thống trong benchmark đều gọi chung `flat_rag.generate()` với cùng `ANSWER_SYSTEM`, cùng `MODEL_STRONG`, cùng `max_tokens=500`, và cache `llm_cache.jsonl` lưu lại cả độ trễ gốc (`sec`) để replay khi cache hit. Chỉ có `context` đưa cho generator khác nhau. Khi chạy song song qua `imap()`, mỗi worker dùng bộ đếm riêng trong `threading.local()` (`_local.usage`), sau khi xong gọi `_merge(parent, child)` dưới khóa `_lock` để cộng dồn token/calls/seconds về thread cha.
2. **Metadata trong `data/raw/` (`kb/crawl.py`):** Mỗi trang có `url`, `title`, `section`, `prev`, `next`, `links`, `symbols` (và `slug`, `markdown` khi `read_page()` đọc). `links` và `next` dùng trong Part 3 (`tool_follow_links`) và Part 5 (cạnh `LINKS_TO`, `NEXT`); `symbols` dùng trong Part 5 để tạo cạnh `MENTIONS` và tách `obj:<Object>` cho `MEMBER_OF`.
3. **Các loại câu hỏi (`data/questions.json`):** 25 câu gồm 6 loại: `single_hop` (13), `multi_hop` (4), `cross_component` (3), `aggregation` (2), `conflict` (1: `q11`), `unanswerable` (2: `q24`, `q25`). Dự đoán `flat` sẽ yếu ở `conflict`, `multi_hop` và `cross_component` do top-k chunk dễ bỏ sót trang thứ hai hoặc chỉ lấy một phía khi tài liệu mâu thuẫn.

## 1. Khám phá corpus

| Section | Số trang | Section | Số trang |
|---|---|---|---|
| `timeline-js` | 24 | `best-practices` | 7 |
| `timeline-react` | 21 | `integrations` | 6 |
| `examples` | 13 | `about` | 5 |
| `features` | 12 | `graph-nexus` | 3 |
| `installing` | 10 | `site` | 1 |
| `basics` | 8 | **Tổng** | **110** |

- **Trang dài nhất / ngắn nhất:** `graph-nexus-timeline-js-api` (41.246 ký tự) / `examples-teammessages` (105 ký tự).
- **Số cặp gần trùng (5-word shingle Jaccard ≥ 0.5, khác section):** 16 cặp, chủ yếu giữa `timeline-react-*` và `timeline-js-*` (ví dụ `timeline-react-accessibility` ↔ `timeline-js-accessibility`).
- **Top symbol (số trang xuất hiện):** `Chart.load` (12), `Chart.layout` (10), `Chart.foreground` (8), `Chart.expand` (6), `Chart.setProperties` (6), `Chart.options` (6), `Graph.neighbours` (6), `Chart.merge` (6).
- **Nhận xét:** Corpus có độ trùng lặp cao giữa hai nhánh Timeline JS/React, nhiều trang cực ngắn hoặc cực dài (trang API > 41K ký tự), thông tin liên kết chéo rải rác nhiều trang (`cross_component`/`multi_hop`) và có mâu thuẫn thực tế giữa trang tính năng (`pdf-export`) với trang bảo mật/thư viện bên thứ ba (`q11`), dễ khiến chunk-level retrieval lấy trùng hoặc thiếu vế đối lập.

## 2. Chunking, BM25, flat RAG

So sánh trên 23 câu có gold pages bằng BM25 top-6: `heading_chunks` (808 chunks, median 386 chars) đạt **recall@6 = 93.48%** (đủ toàn bộ gold pages ở **20/23** câu), cao hơn `fixed_chunks` (499 chunks, median 1200 chars) với **recall@6 = 92.03%** (**19/23** câu đủ gold). So sánh trực tiếp qua `flat_rag.answer` trên 6 câu:

| Câu hỏi | Gold page(s) | `fixed` top-6 có gold? | `heading` top-6 có gold? | Context tokens (`fixed` / `heading`) |
|---|---|---|---|---|
| `q01` (WebGL support) | `integrations-webgl` | 1/1 | 1/1 | 1555 / 451 |
| `q06` (Self links centrality) | `features-self-links`, `graph-centrality` | 2/2 | 2/2 | 1808 / 1042 |
| `q09` (Combos in map mode) | `basics-map-mode`, `basics-combos` | 1/2 | 1/2 | 1835 / 1779 |
| `q10` (3D view + map mode) | `features-3d-view`, `basics-map-mode` | 1/2 (sai: báo không có) | 1/2 (đúng) | 1834 / 952 |
| `q11` (PDF third-party lib) | `pdf-export`, `about-security`, `third-party-libraries` | **2/3** (thiếu `pdf-export`) | **3/3** | 1850 / 876 |
| `q18` (Deprecation notice) | `deprecation-process`, `upgrading` | 1/2 | 1/2 | 1805 / 809 |

- **Vì sao breadcrumb và tokenizer tách `camelCase` giúp BM25?** Breadcrumb (`PDF Export > Dependencies`, `3D View > Limitations`) đưa ngữ cảnh phân cấp vào mỗi section ngắn nên BM25 khớp được các từ khóa câu hỏi dù đoạn thân ngắn (ví dụ `q10`: chunk `3D View > Limitations` lên rank #1 thay vì bị cắt rời ở chunk cố định, giúp tiết kiệm ~50% token context và sửa hẳn lỗi trả lời sai của `fixed`). Tokenizer tách `GraphNexus.webGLSupport()` thành `graphnexus.webglsupport`, `graphnexus`, `webglsupport`, `graph`, `nexus`, `web`, `gl`, `support` giúp khớp chính xác cả tên API lẫn từ mô tả rời rạc.

## 3. Agentic loop

Trên 25 câu trong benchmark, `agentic` dừng ngay bước 1 ở 21/25 câu nhờ `heading` BM25 đã đủ mạnh; các câu chạy nhiều bước minh họa đủ các cơ chế dừng:

| Câu | Số bước | Chuỗi hành động | Dừng vì |
|---|---|---|---|
| `q01` (dừng ngay bước 1) | 1 | `answer()` | Judge xác định `sufficient=True` ngay từ search đầu |
| `q13` (tìm thêm) | 2 | `search("Nexus Timeline 2.0 replacement for closed groups")` → `answer()` | Đủ ngữ cảnh sau khi search lại |
| `q07` (mở toàn trang) | 2 | `open_page(graph-nexus-features-graph-centrality)` → `answer()` | Đủ chi tiết về `betweenness` sau khi đọc cả trang |
| `q24` (unanswerable) | 2 | `search("Graph Nexus commercial license pricing")` → `answer()` | Judge kết luận `sufficient=False` và generator từ chối trả lời |

*(Ghi chú: trong lần chạy với `gemini-3.1-flash-lite-preview`, judge ưu tiên `open_page` và `search` thay vì `follow_links`.)*
- **Chi phí so với `flat`:** `agentic` tốn trung bình **2.2 LLM calls/câu** (gấp 2.2 lần `flat` = 1.0 call), **2.087 / 139 tokens** và **\$0.0030/câu** (đắt hơn `flat` \$0.0021/câu ~43%, độ trễ 9.27s vs 6.02s), đổi lại tăng accuracy từ **96% → 98%** (sửa được `q07` aggregation).

## 4. Compiled wiki

- **Dòng `CONFLICT:` tìm được (`data/wiki/export.md` & `_lint.md`):**
  > `CONFLICT: PDF export requires no external dependencies [graph-nexus-features-pdf-export] vs PDF export requires PDFKit and can optionally use SVG-to-PDFKit [graph-nexus-integrations-third-party-libraries].`
- **Kiểm tra trên trang gốc:** Chính xác 100%. Trang `graph-nexus-features-pdf-export.md` mục `## Dependencies` ghi *"None. The PDF writer is built into Nexus..."*, trong khi `graph-nexus-integrations-third-party-libraries.md` mục `## Runtime dependencies` ghi *"PDF export uses PDFKit and can also use SVG-to-PDFKit"* (và `graph-nexus-about-security.md` cũng nêu PDFKit).
- **Chi phí index wiki (`out/index_costs.json`):** `122` lời gọi ghi nhận trong bản full (`180.484` token vào / `44.981` token ra, `718.1s`, `\$0.4385`; thêm 10 trang đầu đã cache từ smoke test `--limit 10` tổng cộng 132 calls cho 110 trang + 22 chủ đề).

## 5. Knowledge graph

Tổng **666 nodes**, **2.487 edges** (`deterministic`: 1.242, `derived`: 875, `llm`: 370):

| Lớp | Loại node / quan hệ | Số lượng |
|---|---|---|
| `deterministic` | `Page` (110), `Section` (11), `Symbol` (266), `Object` (11) · `MENTIONS` (434), `LINKS_TO` (347), `MEMBER_OF` (256), `IN_SECTION` (110), `NEXT` (95) | 398 nodes · 1.242 cạnh |
| `llm` | `Option` (86), `Feature` (57), `Value` (32), `Method` (28), `Library` (26), `Component` (21), `Event` (9), `Mode` (9) · `CONFIGURED_BY` (130), `PART_OF` (95), `REQUIRES` (81), `DEFAULT_IS` (39), `ALTERNATIVE_TO` (9), `INCOMPATIBLE_WITH` (7), `REPLACED_BY` (5), `IGNORES` (4) | 268 nodes · 370 cạnh |
| `derived` | `MENTIONED_IN` (505), `RELATED` (370) | 875 cạnh |

- **Tỉ lệ triple bị loại (trên 373 triple thô):** sai ontology (quan hệ ngoài `RELATIONS`) **0.0%** (0/373), sai evidence (`evidence_ok == False`) **0.8%** (3/373).
- **3 triple hữu ích nhất:**
  1. `3D view -[INCOMPATIBLE_WITH]-> map mode [graph-nexus-features-3d-view]` (`"Map mode is always 2D: view3d is ignored while a map is shown."`)
  2. `PDF Export -[REQUIRES]-> PDFKit [graph-nexus-integrations-third-party-libraries]` (`"PDF export uses PDFKit and can also use SVG-to-PDFKit."`)
  3. `focal -[DEFAULT_IS]-> 1500 [graph-nexus-features-3d-view]` (`"| focal | Distance from the eye to the orbit pivot, in world units (default 1500)."`)
- **1 triple sai lọt qua bộ lọc và lý do:** `Graph Centrality -[PART_OF]-> PageRank [graph-nexus-features-graph-centrality]` (evidence: `"PageRank is a variant of eigencentrality"`). Triple này lọt qua vì quan hệ `PART_OF` hợp lệ về ontology và câu trích dẫn có thật trên trang (`evidence_ok` chỉ kiểm tra chuỗi trích dẫn chứ không kiểm tra chiều logic `head`/`tail`).

## 6. GraphRAG

- **q11 (mâu thuẫn PDF):** `seeds` tìm được `ent:pdf export`, `ent:library`, `ent:export`, `ent:nexus` cùng 3 trang BM25. Với `HUB_DEGREE=40`, subgraph có **81 nodes, 217 edges**; 6 trang top được gắn đoạn văn là `pdf-export`, `with-webpack`, `api`, `with-plain-javascript`, `with-rollup`, `third-party-libraries` (lấy được cả `pdf-export` lẫn `third-party-libraries`, tốt hơn `fixed` nhưng vẫn mất `about-security` so với `heading` flat). Tuy nhiên câu trả lời vẫn chọn phía PDFKit (`0.5` điểm) vì nhiều cạnh LLM nhấn mạnh `REQUIRES PDFKit` hơn 1 câu `"None"` ở trang `pdf-export`.
- **Nếu bỏ hub cut-off (`HUB_DEGREE = ∞`):** subgraph phình hơn gấp đôi lên **182 nodes, 459 edges**; các trang hub như `site` và `graph-nexus-api` tràn vào top-6 và đẩy mất trang gold `graph-nexus-integrations-third-party-libraries` khỏi danh sách ngữ cảnh.

## 7. Benchmark

Dán từ `out/benchmark.md` (25 câu · `MODEL_STRONG = gemini-3.5-flash-lite`, giá tham chiếu `strong 1.5/7.5`, `fast 0.75/3.75` USD/1M tokens):

| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
|---|---|---|---|---|---|---|---|
| closed_book | 28% | 0% | 8.04 | 1.0 | 41 / 83 | 0.0007 | 0 |
| flat | 96% | 93% | 6.02 | 1.0 | 1051 / 67 | 0.0021 | 0 |
| agentic | 98% | 92% | 9.27 | 2.2 | 2087 / 139 | 0.0030 | 0 |
| wiki | 66% | 100% | 5.76 | 1.0 | 1664 / 53 | 0.0029 | 0 |
| graph | 74% | 80% | 3.32 | 1.0 | 2744 / 44 | 0.0044 | 0 |
| hybrid | 82% | 98% | 4.54 | 1.0 | 2923 / 45 | 0.0047 | 0 |

1. **Hệ thống thắng theo loại câu:** `agentic` đạt **100%** ở `single_hop` (13/13), `multi_hop` (4/4), `cross_component` (3/3), `aggregation` (2/2) và `unanswerable` (2/2) — thắng `flat` ở `aggregation` nhờ tự `open_page` trên `q07` để không sót `betweenness`. `wiki` thắng duy nhất ở `conflict` (**100%** trên `q11` nhờ mục `CONFLICT:` gom sẵn hai phía), trong khi `flat`/`agentic`/`graph`/`hybrid` chỉ đạt 50% ở `q11`. `hybrid` phục hồi `cross_component` lên **100%** (so với 67% của `graph`) nhờ bổ sung chunk cho `q14`.
2. **Recall và accuracy (trường hợp recall cao mà vẫn sai):** Recall không đảm bảo accuracy. `wiki` đạt **100% recall** nhưng chỉ **66% accuracy** vì bước nén `page_notes` (≤10 facts/trang) làm mất chi tiết nhỏ: ở `q03`, `q04`, `q08`, `q09`, `q15`, `q22`, dù trang nguồn được trích đúng slug trong bài wiki, fact cụ thể bị tóm lược mất nên generator trả lời `"The documentation does not cover this."`. Tương tự ở `hybrid` `q03` và `q17`, chunk tốt nhất chọn cho mỗi trang trong `MAX_PAGES=6` không chứa đúng đoạn định nghĩa cần hỏi.
3. **Điểm hoà vốn:** So với `flat` (\$0.00208/câu), cả `wiki` (\$0.00289/câu), `graph` (\$0.00444/câu) và `hybrid` (\$0.00472/câu) đều **đắt hơn trên mỗi câu hỏi** (do token ngữ cảnh lớn hơn: 1.664–2.923 vs 1.051), nên chi phí index một lần (\$0.4385 cho wiki, \$0.4065 cho graph) **không bao giờ hoà vốn** so với `flat`. Chỉ khi so `wiki` với `agentic` (\$0.00296/câu), mức tiết kiệm \$0.00007/câu cần tới **~6.411 câu hỏi** mới hoàn vốn index (nhưng lại thua 32 điểm % accuracy).
4. **Kiểm tra tay 5 câu của judge & bootstrap CI 95%:** Kiểm tra tay 5 cặp (`flat-q07`, `flat-q11`, `wiki-q03`, `wiki-q11`, `graph-q14`) cho thấy **đồng ý 5/5** với điểm judge. Tuy nhiên dùng cùng `gemini-3.5-flash-lite` cho cả generator và judge có nguy cơ thiên lệch tự ưu tiên văn phong của chính mình (self-preference) hoặc câu trả lời dài/có vẻ chắc chắn. Với mẫu 25 câu, bootstrap 1.000 lần cho thấy: `flat - wiki = +30.0 pp` (CI `[+12.0, +50.0]` pp), `flat - graph = +22.0 pp` (CI `[+8.0, +36.0]` pp) và `flat - hybrid = +14.0 pp` (CI `[+4.0, +28.0]` pp) đều có ý nghĩa thống kê (không chứa 0), còn `agentic - flat = +2.0 pp` (CI `[0.0, +6.0]` pp) **chưa đủ bằng chứng** kết luận `agentic` hơn `flat`.
- **Giới hạn:** Cỡ mẫu nhỏ (25 câu, đặc biệt `conflict` n=1, `aggregation` n=2), chạy 1 lần, giá token trong `.env` là placeholder (`1.5/7.5` và `0.75/3.75`), và judge dùng cùng model với generator.

## 8. Khuyến nghị

> *"Với một bộ tài liệu SDK thật của công ty (~100–500 trang), tôi sẽ chọn **Flat RAG với `heading_chunks` + BM25 (tách `camelCase`), nâng cấp có chọn lọc sang `agentic` cho câu hỏi phức tạp**, vì trên corpus này `flat` đạt **96% accuracy** với độ trễ 6.02s, chi phí chỉ **\$0.0021/câu** và **0 USD chi phí index**, vượt xa cả `wiki` (66%) lẫn `graph` (74%) có ý nghĩa thống kê. `compiled wiki` chỉ đáng dùng như công cụ lint tự động để phát hiện mâu thuẫn tài liệu (`CONFLICT:` ở `q11`), còn `graph`/`hybrid` chỉ nên cân nhắc khi bài toán đòi hỏi suy luận đa bước trên quan hệ có cấu trúc dày đặc mà văn bản gốc không đặt cạnh nhau."*
