# Báo cáo Day 22

| Mục | Nội dung (kèm tệp, step hoặc ID làm nguồn) |
|---|---|
| 1 · Môi trường: link fork, commit, GPU (hoặc chỉ CPU), phiên bản Python và TRL | _(điền)_ |
| 2 · Dữ liệu và calibration (240 ID, dự đoán zero-std) | _(điền)_ |
| 3 · Trace và 4 metric train của mỗi profile; so `frac_reward_zero_std` với dự đoán; giải thích rollout reuse | _(điền)_ |
| 4 · Dev và ngưỡng đánh giá | **Dev** gồm 160 bài, 4 mẫu thường và 1 mẫu greedy mỗi bài cho mỗi checkpoint. Pass@1 / pass@4 lần lượt là Base 55,47% / 81,25%, GRPO 98,28% / 100% và DAPO 99,84% / 100%. CI 95% của Δ pass@1 so với Base là [38,44; 47,03] điểm phần trăm cho GRPO và [40,00; 48,59] cho DAPO. Tỷ lệ đúng định dạng của Base, GRPO và DAPO lần lượt là 99,38%, 99,63% và 100%, tính trên 800 completion mỗi checkpoint. Nguồn `results/dev.json` (`coverage`, `checkpoints`, `comparisons`). <br> **Ngưỡng đã chọn trên dev.** Hai adapter cải thiện pass@1 trên 42 điểm phần trăm. Mức tăng tối thiểu 5 điểm phần trăm bảo đảm lợi ích thực tế khi chuyển sang họ bài mới, và cận dưới CI 95% phải lớn hơn 0 để có bằng chứng về cải thiện. Pass@4 phải duy trì ít nhất mức Base. Tỷ lệ định dạng tối thiểu 99% giữ chất lượng đầu ra gần mức 99,38% của Base. Mức giảm pass@1 tối đa 5 điểm phần trăm mỗi họ giới hạn suy giảm bị che bởi trung bình toàn tập. Nguồn `ACCEPTANCE.yaml`. <br> **Held-out.** Kết quả, quyết định và phân tích lỗi sẽ được điền sau khi chấm held-out bằng protocol đã khóa. |
| 5 · FPR, score inflation, exploit mới, cách vá (mô tả ở đây, không sửa `rlvr/verifiers.py` sau khi lock protocol), và ví dụ câu trả lời đúng vẫn được chấm đúng | _(điền)_ |
| 6 · Bonus (S1–S4) đã làm, hoặc ghi không làm | _(điền)_ |

Nếu chưa có run GPU, ghi `CHƯA ĐO` ở các mục cần số liệu và nêu lý do. Với mỗi kết quả định lượng, chỉ rõ nguồn, đơn vị và mẫu số.
