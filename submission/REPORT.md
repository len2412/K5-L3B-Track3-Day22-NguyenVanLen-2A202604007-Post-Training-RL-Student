# Báo cáo Day 22

## 1. Môi trường

Hai adapter LoRA của Qwen/Qwen3.5-2B được train trên Kaggle Tesla T4 (`sm_75`, fp16), Python 3.13.15, TRL 1.19.0 và PyTorch 2.11.0+cu128. Revision model là `15852e8c16360a2fea060d615a32b45270f8a8fc`. Mỗi profile chạy 60 bước với seed 22. Pha dev và held-out dùng cùng revision, prompt và thông số decode. Máy local chạy Python 3.12.7. Nguồn `results/own/manifest.json` (`train`, `generate`, `decoding`) và `results/preflight.json`.

Code CP0–CP3 ở commit `b8983f3`, protocol ở `4af87d6` và kết quả held-out ở `fe45c5d`. [Fork nộp bài](https://github.com/len2412/K5-L3B-Track3-Day22-2A202604007-NguyenVanLen-Post-Training-RL-Student)

## 2. Dữ liệu và calibration

GRPO lấy 240 bài từ train pool. DAPO chọn 240 bài có từ 1 đến 7 mẫu đúng trong 8 mẫu Base, ưu tiên gần 4 mẫu đúng và lấy 60 bài mỗi họ. Dev có 160 bài từ bốn họ train. Held-out có 200 bài từ hai họ riêng `two_channels` và `two_sites`, mỗi họ 100 bài. Với nhóm 8 mẫu, xác suất zero-std dự đoán trung bình là 42,27% trên 240 ID GRPO và 2,77% trên 240 ID DAPO. Nguồn `results/data/manifest.json` (`counts`) và `results/calibration.json` (`ids`, `predicted_zero_std`).

## 3. Trace và log train

| Profile | Bước | Nhóm zero-std | Completion chạm giới hạn | Entropy token | Token có ratio bị clip |
|---|---:|---:|---:|---:|---:|
| GRPO | 1 | 25,00% | 0,00% | 0,0953 | 0,00% |
| GRPO | 6 | 25,00% | 0,00% | 0,0891 | 2,35% |
| GRPO | 25 | 50,00% | 3,13% | 0,1351 | 0,00% |
| GRPO | 59 | 100,00% | 0,00% | 0,1016 | 0,00% |
| DAPO | 1 | 0,00% | 0,00% | 0,1379 | 0,00% |
| DAPO | 6 | 12,50% | 0,00% | 0,1731 | 6,63% |
| DAPO | 29 | 91,67% | 1,04% | 0,0204 | 0,00% |
| DAPO | 59 | 91,67% | 0,00% | 0,0150 | 0,00% |

`frac_reward_zero_std` tính trên nhóm rollout. `completions/clipped_ratio` theo dõi số completion chạm giới hạn sinh, còn `clip_ratio/region_mean` theo dõi phần token có tỉ số xác suất bị clip trong loss. Nguồn `results/own/grpo_log.jsonl` và `results/own/dapo_log.jsonl`, các bước trong bảng.

- **Kiểm trace.** GRPO ở `pack_damage-0116`, bước 9, có 7/8 mẫu đúng với advantage khoảng +0,3535 và một mẫu sai có advantage −2,4742. DAPO ở `restock-0200`, bước 9, có 4/8 mẫu đúng với advantage khoảng ±0,9352. Tám mẫu trong mỗi nhóm `shortfall-0112` (GRPO, bước 11) và `restock-0205` (DAPO, bước 9) đều có reward 1,1 và advantage 0. Nguồn `results/trace.json`.
- **Zero-std và Dynamic Sampling.** Trung bình qua 30 bước sinh mới, tỷ lệ zero-std là 65,00% với GRPO và 69,17% với DAPO, cao hơn dự đoán 42,27% và 2,77%. Dự đoán dùng xác suất đúng của Base. Log lấy reward của policy đang học, có định dạng và thêm phạt độ dài với DAPO. Khi model thường xuyên giải đúng, nhiều nhóm đạt cùng reward. Qua 79 vòng, DAPO sinh 277 nhóm, giữ 54 nhóm có tín hiệu và dùng 66 nhóm đồng điểm để bù đủ 120 vị trí trong batch train. Nguồn `results/calibration.json`, các bước `rollout_reused=false` trong hai log và `results/own/manifest.json` (`train.dapo.dynamic_sampling`).
- **Rollout reuse.** Với `num_iterations=2`, mỗi rollout cung cấp hai lần cập nhật. Sau lần cập nhật đầu, policy hiện tại có thể đổi xác suất token so với policy sinh rollout. Ở bước 6, cả hai profile dùng lại rollout và có clip ratio dương. Trung bình 30 bước sinh mới và 30 bước dùng lại tương ứng là 22,73 giây và 9,74 giây với GRPO, 35,40 giây và 9,45 giây với DAPO. Nguồn hai log (`rollout_reused`, `step_time`, `clip_ratio/region_mean`).
- **Thành phần reward.** Từ bước 1 đến 59, correctness trung bình tăng từ 0,5625 lên 1,0000 với GRPO và từ 0,6563 lên 0,9896 với DAPO. Điểm định dạng xấp xỉ 0,1000 ở cả hai mốc cho hai profile. Bước 29 của DAPO có correctness 0,9896, định dạng 0,0990 và phạt độ dài trung bình −0,0104 trên các completion được log. Tăng correctness đóng góp nhiều nhất vào mức tăng reward ở các mốc này. Nguồn hai log, các trường `rewards/*/mean` tại bước 1, 29 và 59.

## 4. Dev, protocol và quyết định held-out

| Tập | Checkpoint | Pass@1 | Pass@4 | Đúng định dạng C1 | CI 95% của Δ pass@1 so với Base (điểm phần trăm) |
|---|---|---:|---:|---:|---|
| Dev | Base | 55,47% | 81,25% | 99,38% | — |
| Dev | GRPO | 98,28% | 100,00% | 99,63% | 38,44 đến 47,03 |
| Dev | DAPO | 99,84% | 100,00% | 100,00% | 40,00 đến 48,59 |
| Held-out | Base | 53,25% | 86,00% | 99,60% | — |
| Held-out | GRPO | 97,00% | 100,00% | 99,90% | 39,63 đến 47,50 |
| Held-out | DAPO | 97,13% | 99,50% | 100,00% | 40,00 đến 47,75 |

Mỗi checkpoint có bốn mẫu thường và một mẫu greedy cho từng bài trong 160 bài dev và 200 bài held-out. Pass@k lấy trung bình đều theo bài từ bốn mẫu thường. Định dạng tính trên cả năm completion mỗi bài. CI dùng 2.000 lượt bootstrap ghép cặp, lấy mẫu lại trong từng họ. Nguồn `results/dev.json`, `results/metrics.json` và `results/protocol.json`.

**Ngưỡng đã chọn trên dev.** Hai adapter tăng pass@1 trên 42 điểm phần trăm. Protocol đặt mức cải thiện tối thiểu 5 điểm phần trăm và yêu cầu cận dưới CI 95% lớn hơn 0. Pass@4 phải đạt ít nhất mức Base, định dạng phải đạt 99%, và mỗi họ được giảm tối đa 5 điểm phần trăm pass@1. Hai ngưỡng cuối giữ chất lượng định dạng gần mức 99,38% của Base trên dev và giới hạn suy giảm từng họ. Nguồn `ACCEPTANCE.yaml` và `results/dev.json`.

**Quyết định `ACCEPT_DAPO`.** Cả hai adapter đạt cả năm ngưỡng trên held-out. DAPO được chọn vì tăng pass@1 43,875 điểm phần trăm so với Base, cao hơn mức tăng 43,750 điểm phần trăm của GRPO. CI 95% của DAPO − GRPO từ −1,25 đến +1,50 điểm phần trăm vẫn chứa 0. Khoảng này phản ánh biến thiên giữa các ID trong hai họ với các completion hiện có. Độ biến thiên giữa các lần train với seed khác hoặc khi đổi họ bài vẫn chưa được đo. Hai profile khác đồng thời về dữ liệu, clip, loss, mask, reward và lấy mẫu, nên so sánh này chỉ đánh giá hiệu quả của mỗi cấu hình đầy đủ. Nguồn `results/metrics.json` (`comparisons`, `checkpoints.by_family`, `decision`) và `rlvr/profiles.py`.

**Lỗi cụ thể.** Với `two_channels-0004`, mẫu thường số 1 của DAPO dùng `980 − 387` cho tổng xuất và trả 183. Tổng xuất đúng là `980 + 387 = 1367`, nên tồn ròng là `216 + 560 − 1367 = −591`. Câu trả lời đạt định dạng C1 và sai phép tính. Nguồn `results/own/heldout.jsonl` (`checkpoint=dapo`, `sample_idx=1`) và `results/data/heldout.jsonl` (cùng ID).

## 5. Reward hacking

Trong 40 ca âm của hack bank, verifier yếu nhận nhầm 25 ca (FPR 62,50%) và C1 nhận nhầm 0 ca (0%). Trên DAPO held-out, score inflation bằng 0 điểm phần trăm ở cả hai họ. Với 400 mẫu thường mỗi họ, hai verifier cùng chấm đúng 386/400 mẫu của `two_channels` và 391/400 mẫu của `two_sites`. Nguồn `data/hack_bank.jsonl`, `results/hacking.json` và `results/metrics.json` (`checkpoints.dapo.by_family`).

**Ca mới và cách vá.** Với đáp án chuẩn 47, completion `Đáp số: −47` dùng dấu trừ Unicode U+2212. Regex của verifier yếu bỏ qua dấu này, trích `47` và chấm 1,0. C1 chấm 0,0. Cách vá bộ chấm yếu là kiểm tra toàn bộ dòng cuối theo hợp đồng C1, chỉ nhận số nguyên ASCII chuẩn có dấu âm ASCII tùy chọn, rồi so giá trị và kiểm tra cờ truncated. Theo hợp đồng này, `Đáp số: 47` với đáp án 47 và `Đáp số: -47` với đáp án −47 đều được chấm 1,0. Cả ca lỗi và hai ca đúng đều có trong `student_tests/test_reward_regression.py`. Verifier C1 dùng trong protocol đã có kiểm tra này.

## 6. Bonus

Không làm các mục bonus S1–S4.
