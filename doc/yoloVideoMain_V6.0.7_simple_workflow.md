# CutSealant 簡化流程（目前版本）

1. YOLO 只檢測 `config/inference_roi.json` 指定的 ROI；粗黃框標示範圍。**base 代表空底座**，偵測後以青色框及 Base 標籤顯示，面板顯示 Base ready - waiting for carrier。
2. **base -> carrier** 代表新循環：記住先前已看到 base，carrier 出現且中心通過相機對位 ROI 後，立即開始檢測產品；不要求 base 與 carrier 同時可見。程式啟動時若只有 carrier、尚未看到 base，則等待 base。
3. 面板依序顯示：Base detected in ROI、Base -> Carrier: new cycle、Inspecting cases、Carrier -> Base: cycle ended。以新循環的載具框分成 01 左上、02 右上、03 左下、04 右下；保留載具框與已發現位置，直到循環結束，不要求四個位置都有產品。
4. 每個產品各自累計，連續 **10 個處理影格 Pass** 才成為 Automatic Pass。產品被遮住或影像無法分析時，只清除該未通過位置的連續計數。carrier 被手或頭遮住時，仍可用記住的載具框檢測可見產品；全部偵測消失不會結束循環或開始新循環。
5. 連續 **5 個處理影格 NG** 標記為可人工複判；只要產品仍被偵測到，就持續 K-means 分析。即使已人工確認 NG，連續 **10 個 OK 影格** 後仍可成為 Automatic Pass，面板顯示恢復計數。按 **M** 才開啟視窗，顯示原失敗圖片；不同意 NG 並確認後成為 Manual Pass。取消、Esc 或關閉視窗不會中止自動分析，也不會重複跳出。M 提示移至流程面板下方，避免遮住面板。
6. 自動或人工通過的位置保持 Pass，本循環內不再執行 K-means；其他未通過位置繼續檢查。人工視窗開啟期間若自動通過，舊視窗的確認不能覆蓋 Pass。至少一個產品且所有已發現位置都通過後亮綠燈，顯示 All cases passed - waiting for base。新發現的位置仍須通過。
7. **carrier -> base**：連續看到只有 base、沒有 carrier 達 `absent_tolerance_frames`（預設 5 影格），確認載具已移出。所有產品已通過則存為 Completed；未全部通過則存為 Incomplete，不計入完成產量。清除產品記憶後，下一次 base -> carrier 立即開始新循環。不需要等待最短綠燈保持時間。
8. base 與 carrier 同時出現時，以 carrier 優先，不結束或重啟循環；短暫 base 偵測未達門檻也不會重啟。沒有偵測到任何物件時保留循環，不當作看到空底座。
9. **X 終止**不需確認；保留 Terminated 紀錄、關閉人工視窗並清除記憶，等待再次 base -> carrier。**Q 離開**時，尚未結束的循環記為 Interrupted。相機對位錯誤須修正後按 **C**，再等待 base -> carrier；X 不會解除錯誤。
10. 舊模型未設定 base 類別時，保留以 carrier 穩定與消失判斷循環的方式。

```ini
[DETECTION_SETTINGS]
case_pass_consecutive_frames = 10
case_fail_consecutive_frames = 5
```

影格計數為實際處理的推論結果，不是畫面更新次數。人工 Pass 會影響該位置與整體燈號。只有 Completed 循環寫入生產統計；所有結束狀態寫入 `logs/cycles_<session>.jsonl`。人工複判 CSV 的 `sealant_index` 為 0–3，畫面顯示為 01–04。

限制：base 必須代表空底座；放入載具前須至少偵測到一次。每個象限最多一個產品，循環中載具位置、方向與大小固定、不更換產品。完全沒被偵測到的產品無法記住；連續誤判為只有 base 仍可能提早結束循環，目前沒有額外硬體到位感測器。

詳細說明：[目前工作流程](yoloVideoMain_V6.0.7_workflow.md)、[測試與人工驗收](testing.md)。
