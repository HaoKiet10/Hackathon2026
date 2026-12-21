# Xếp vải theo bộ

Mỗi file đầu vào mô tả một tấm vải và số lượng miếng cần cho một bộ hoàn chỉnh. Mục tiêu là xếp được nhiều bộ nhất trên tấm vải, với khe tối thiểu 1 mm giữa các miếng. Repo đọc bộ dữ liệu 1.000 file từ `dataset/train`.

## Cài đặt và chạy

### Lần đầu

Cần Python 3.11 trở lên và trình biên dịch `g++` hỗ trợ C++17. Kiểm tra `python --version` và `g++ --version` trong PowerShell. Nếu thiếu `g++` trên Windows, cài GCC qua MinGW-w64 và thêm thư mục `bin` chứa `g++.exe` vào `PATH`. Nếu repo chưa có `dataset/train`, clone dữ liệu một lần từ thư mục gốc của `Hackathon2026`.

```powershell
git clone https://github.com/miqua2308/ITHackathon.git dataset
```

Vẫn từ thư mục gốc của `Hackathon2026`, vào `enhanced-nesting` và cài môi trường của solver.

```powershell
Set-Location enhanced-nesting
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python build_packing.py
python -m unittest discover -s tests
```

`build_packing.py` biên dịch bộ xếp C++ thành `src/_packing.dll` trên Windows. Nếu PowerShell chặn script kích hoạt, dùng trực tiếp `.\.venv\Scripts\python.exe` ở những chỗ ghi `python` sau bước tạo môi trường.

### Các lần sau

Từ thư mục gốc của `Hackathon2026`, vào `enhanced-nesting` và kích hoạt lại môi trường.

```powershell
Set-Location enhanced-nesting
.\.venv\Scripts\Activate.ps1
python main.py solve ../dataset/train/set_000000.json --out results/solution.json
```

Chạy lại `python build_packing.py` khi sửa `src/packing.cpp` hoặc khi thiếu thư viện đã build. Nếu dữ liệu đã được clone ở chỗ khác, truyền đường dẫn JSON trực tiếp cho `solve` hoặc dùng `--data` với `benchmark` và `analyze`.

## Thuật toán

Dùng tên ở cột đầu với `--strategy`. Các tên này cũng xuất hiện trong kết quả benchmark.

| Tên dùng trong lệnh | Cách xếp |
|---|---|
| `greedy-plus` | Dùng hình chữ nhật bao từng miếng. Thử nhiều thứ tự, góc xoay và quy tắc MaxRects để đặt chúng vào các ô còn trống. |
| `pairing-plus` | Bắt đầu từ Greedy+. Ghép những miếng có thể dùng chung một hộp bao nhỏ hơn. Thử chọn cặp theo số lượng từng bộ và theo tổng số lượng trên cả tấm. Ghép thêm hai bản của cùng một cặp thành nhóm 4 miếng khi hộp bao của nhóm nhỏ hơn hai hộp của cặp ít nhất 3,5%. |
| `contour` | Bắt đầu từ Greedy+. Dùng biên của từng miếng để tìm khoảng trống trên các dải ngang. |
| `hybrid-plus` | Kết hợp Pairing+, chỉnh góc của cặp, thử cách chọn cặp khác và chạy nhiều cấu hình Contour. |
| `hybrid-compact` | Lấy layout Hybrid+ làm mốc. Thử thêm một bộ bằng cách nén layout của các miếng lớn, rồi chèn miếng nhỏ vào phần vải còn trống, kể cả khe giữa hai miếng đã ghép. Nếu không thêm được bộ nào, thử lại bước nén với seed mới cho đến khi hết thời gian. |

## Lệnh và chế độ chạy

Chạy tất cả lệnh bên dưới từ `Hackathon2026/enhanced-nesting`. Xem danh sách cờ bằng `python main.py solve --help` hoặc thay `solve` bằng chế độ cần xem.

| Chế độ | Dùng khi |
|---|---|
| [`solve`](#solve) | Xếp một file và xuất layout JSON. |
| [`benchmark`](#benchmark) | Chạy một hoặc nhiều thuật toán trên cùng danh sách file rồi tổng hợp kết quả. |
| [`analyze`](#analyze) | Xem các cách ghép cặp mà solver tìm được. |
| [`validate`](#validate) | Kiểm tra một layout JSON đã có. |

### solve

Lệnh tối giản cần file đầu vào và `--out`. Mặc định dùng **Hybrid Compact**. Thêm `--strategy` để chọn bất kỳ thuật toán nào trong bảng trên.

```powershell
python main.py solve ../dataset/train/set_000000.json --out results/solution.json
python main.py solve ../dataset/train/set_000000.json --strategy pairing-plus --out results/pairing-solution.json --svg results/pairing-layout.svg
```

| Cờ | Tác dụng |
|---|---|
| `--strategy TÊN` | Chọn một thuật toán. Mặc định là `hybrid-compact`. |
| `--out FILE` | Đường dẫn JSON đầu ra. Bắt buộc. |
| `--svg FILE` | Xuất thêm hình SVG của layout. |
| `--trace THƯ_MỤC` | Lưu nhật ký và ảnh các bước tìm nghiệm. |
| `--pairs THƯ_MỤC` | Lưu JSON phân tích cặp và hình minh họa các cặp nổi bật. |
| `--boxes` | Vẽ thêm hình chữ nhật bao trong SVG layout hoặc ảnh từng bước. |

### benchmark

Muốn thử nhanh, chạy hai file với thiết lập mặc định của benchmark.

```powershell
python main.py benchmark --limit 2
```

`python main.py benchmark` chạy **cả 5 thuật toán trên toàn bộ 1.000 file** với một worker. Chọn `--strategy hybrid-compact` nếu chỉ cần chạy Hybrid Compact. Có thể thay tên đó bằng một trong bốn thuật toán còn lại.

```powershell
# Hybrid Compact trên toàn bộ 1.000 file
python main.py benchmark --strategy hybrid-compact --workers 8 --time-limit 100 --artifacts 0 --save-solutions --out results/compact-full
# Cả 5 thuật toán trên đúng 32 file trong val.txt
python main.py benchmark --dataset-file ../validation/val.txt --workers 8 --time-limit 100 --save-solutions --out results/val32
```

| Cờ riêng của benchmark | Tác dụng |
|---|---|
| `--strategy TÊN` | Chạy một thuật toán. Mặc định `enhanced` chạy cả 5 bản. |
| `--out THƯ_MỤC` | Nơi lưu báo cáo. Mặc định `results/benchmark`. Dùng thư mục mới khi muốn giữ lần chạy trước. |
| `--workers N` | Số tiến trình xử lý các file song song. Mặc định 1. |
| `--artifacts N` | Vẽ layout và lưu trace cho N file đầu. Mặc định 1. Dùng 0 để tắt phần vẽ. |
| `--save-solutions` | Lưu JSON layout của mọi lượt chạy. |
| `--boxes` | Vẽ thêm hình chữ nhật bao trong các hình layout. |

Benchmark lưu số liệu từng file trong `results.csv` và `results.json`, thống kê trong `summary.json` và `comparison.md`, cùng danh sách các nhóm trong `splits.json`. `summary.json` ghi thêm ID của những file thực sự đã chạy. Mean là coverage trung bình theo file. Best và worst là các file có coverage cao nhất và thấp nhất. Một bộ chỉ được tính khi đủ mọi miếng theo đề. Layout lỗi hoặc quá hạn bị tính 0 bộ.

### analyze

Lệnh dưới chạy phần tìm cặp theo biên hình học và lưu `pairs.json` cùng các hình minh họa vào `results/pairs/set_000000`.

```powershell
python main.py analyze --dataset set_000000
```

Dùng `--out THƯ_MỤC` để đổi nơi xuất, hoặc `--draw-count N` để chọn số hình cặp được vẽ. Mặc định vẽ tối đa 6 hình mỗi file. `analyze` dùng chung các cờ chọn file với `benchmark` và mặc định đọc toàn bộ thư mục dữ liệu nếu bỏ các cờ lọc.

### validate

Truyền file đề trước, rồi đến JSON layout đã xuất.

```powershell
python main.py validate ../dataset/train/set_000000.json results/solution.json
```

Lệnh trả về số bộ hợp lệ và danh sách lỗi, gồm sai số lượng, hình bị biến dạng, miếng vượt mép hoặc khe dưới 1 mm. Dùng `--svg FILE` để vẽ layout và `--boxes` để hiện thêm hộp bao. Với kết quả benchmark đã lưu bằng `--save-solutions`, có thể kiểm tra chéo cả lô bằng `python audit_enhanced.py results/val32`. Script này dùng `nesting.checker` ngay trong repo. Nếu benchmark chạy với `--data` tùy chỉnh, truyền cùng thư mục đó cho script kiểm tra.

### Cờ chọn file cho benchmark và analyze

| Cờ | Tác dụng |
|---|---|
| `--data THƯ_MỤC` | Thư mục chứa đề JSON. Mặc định `../dataset/train`. |
| `--split NHÓM` | Chọn `all`, `development`, `validation` hoặc `holdout`. Mặc định `all`. Với 1.000 file, ba nhóm chia theo seed có lần lượt 700, 150 và 150 file. |
| `--dataset ID` | Chọn một ID như `set_000000`. Lặp lại cờ này để chọn nhiều file. |
| `--dataset-file FILE` | Đọc danh sách ID hoặc tên file JSON từ file văn bản. Mỗi dòng có thể ghi `set_000000` hoặc `set_000000.json`. Nếu truyền thêm `--dataset`, solver lấy cả hai danh sách. |
| `--limit N` | Lấy N file đầu sau khi lọc. |

`val.txt` của `Hackathon2026` có 32 file cố định. Dùng `--dataset-file ../validation/val.txt` để chạy danh sách đó. `--split validation` chọn nhóm 150 file của cách chia theo seed. Khi dùng danh sách cùng một `--split` cụ thể, mọi ID trong danh sách phải thuộc nhóm đã chọn.

### Cờ thời gian và tìm kiếm

| Cờ | Chế độ hỗ trợ | Tác dụng |
|---|---|---|
| `--time-limit GIÂY` | `solve`, `benchmark`, `analyze` | Giới hạn thời gian mỗi file. Với benchmark, giới hạn tính riêng cho mỗi thuật toán trên mỗi file. Mặc định 120 giây. |
| `--seed N` | `solve`, `benchmark`, `analyze` | Mặc định 2026. Seed điều khiển cách chia dữ liệu và các lượt thử thay đổi thứ tự xếp của solver. |
| `--rotation-step ĐỘ` | `solve`, `benchmark` | Bước góc trong bộ xếp theo hình chữ nhật. Mặc định 90°. |
| `--threshold TỶ_LỆ` | `solve`, `benchmark` | Mức giảm diện tích hộp bao tối thiểu khi chọn cặp. Mặc định 0. Ví dụ `0.05` yêu cầu giảm ít nhất 5%. |
| `--no-pairing` | `solve`, `benchmark` | Tắt ghép cặp. |
| `--no-angle-refinement` | `solve`, `benchmark` | Bỏ bước tinh chỉnh góc của cặp trong Hybrid+. |
| `--no-pair-copies` | `solve`, `benchmark` | Không ghép hai bản của cùng một cặp thành nhóm 4 miếng. |
| `--no-compact-reseed` | `solve`, `benchmark` | Chỉ chạy bước nén một lượt với seed mặc định, không thử lại với seed mới. Chạy nhanh hơn nhiều nhưng có thể được ít bộ hơn. |
| `--score gain` | `solve`, `benchmark` | Cách chấm cặp hiện tại là `gain`. Có thể bỏ cờ này. |

Để hạn chế số luồng NumPy khi chạy nhiều worker, có thể đặt `$env:OPENBLAS_NUM_THREADS = '1'` trong cùng phiên PowerShell.

## Mốc đối chiếu

Các số dưới đây được đo ở lần benchmark trước khi đưa bộ solver vào repo này, với seed 2026 và giới hạn 100 giây/file.

| Tập | Hybrid Compact mean coverage | Tổng số bộ |
|---|---:|---:|
| 32 file cố định trong `validation/val.txt` | 82,05% | 615 |
| Toàn bộ 1.000 file | 81,65% | 18.952 |

Sau khi thêm nhóm 4 miếng (đo lại với seed 2026, 100 giây/file, 8 worker, kiểm tra bằng validator):

| Tập | Trước | Sau | File tăng / giảm |
|---|---:|---:|---|
| 32 file trong `validation/val.txt` | 615 bộ (82,05%) | 616 bộ (82,29%) | 1 / 0 |
| 128 file khác trong tập train | 2.419 bộ | 2.427 bộ | 10 / 2 |

Ghép mọi cặp với bản sao của nó (không có ngưỡng 3,5%) làm giảm số bộ, vì hộp lớn hơn khó xếp hơn.

Sau khi thử lại bước nén với seed mới cho đến hết thời gian (cùng cách đo):

| Tập | Trước | Sau | File tăng / giảm |
|---|---:|---:|---|
| 32 file trong `validation/val.txt` | 616 bộ (82,29%) | 618 bộ (82,61%) | 2 / 0 |
| 128 file khác trong tập train | 2.427 bộ | 2.434 bộ | 7 / 0 |

Đổi lại, mỗi file chạy gần hết giới hạn thời gian thay vì trung bình 6,6 giây: 95 giây với `--time-limit 100`, khoảng 115 giây tính từ lúc khởi động với mặc định 120 giây (đo trên 8 file `val` có nhiều miếng nhất, chạy song song). Tăng seed, chọn ngưỡng 3,5% hay đổi độ phân giải dải đều được thử trên 32 file train ngoài `val`: dải mịn hơn (0,6 mm) làm giảm 8 bộ, 48 lượt thử mỗi lần nén chỉ thêm 1 bộ, thêm ngưỡng miếng nhỏ không thay đổi gì. Lời giải có cùng số bộ được xếp theo thời gian chạy; nếu cần chạy nhanh, dùng `--no-compact-reseed`.

Toàn bộ 1.000 file với bản cuối (nhóm 4 miếng và thử lại với seed mới), giới hạn mặc định 120 giây, 8 worker: 19.055 bộ (82,07%), so với 18.952 bộ (81,65%) của bản gốc, tức thêm 103 bộ. Cả 1.000 layout đều hợp lệ (kiểm tra bằng validator của repo và một bộ kiểm tra độc lập), và mọi file dừng tìm kiếm ở 114 giây.

Kết quả chạy mới được lưu trong `enhanced-nesting/results` hoặc thư mục truyền qua `--out`.

## Code nằm ở đâu

| File | Vai trò |
|---|---|
| `main.py`, `src/hybrid.py` | Nhận lệnh, gọi thuật toán và giữ nghiệm tốt nhất đã kiểm tra. |
| `src/portfolio.py`, `src/contour.py`, `src/packing.cpp` | Xếp hình chữ nhật, ghép cặp và xếp theo biên, nén layout bằng C++. |
| `src/input_parser.py`, `src/geometry.py`, `src/patterns.py` | Đọc đề, tính hình học và biểu diễn miếng đơn hoặc cặp ghép. |
| `src/optimization.py`, `src/set_assignment.py`, `src/exporter.py`, `src/validator.py` | Quản lý thời gian, gán bộ hoàn chỉnh, xuất JSON và kiểm tra nghiệm. |
| `src/benchmark.py`, `src/visualization.py` | Chọn file benchmark, ghi báo cáo và vẽ layout. |

Solver thử một số góc và vị trí dựa trên các dải ngang. Checker kiểm tra lại hình thật và cho phép miếng chạm mép vải. Số bộ trong báo cáo là nghiệm hợp lệ tốt nhất tìm được trong giới hạn thời gian.
