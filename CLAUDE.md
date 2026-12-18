# Agent Rules — 项目级

## GitHub 贡献身份（强制）

- 在本仓库及任何 GitHub 贡献（commit / PR / issue / review）中，作者（author）、提交者（committer）与署名身份统一使用：
  **`ClearViper3 <3088663751@qq.com>`**。
- **禁止将 Claude、Anthropic、Claude Code 或任何 AI 助手列为作者、共同作者或贡献者。**
  - 不添加 `Co-Authored-By: Claude ...`、`Generated with Claude Code`、`🤖 Generated with [Claude Code]` 等署名行。
  - 不在代码注释、README、论文、PR 描述或提交信息中标注 Claude / Anthropic 为贡献者。
- 提交前检查：
  ```bash
  git config user.name  "ClearViper3"
  git config user.email "3088663751@qq.com"
  git log -3 --format='%an <%ae> | %cn <%ce> | %s%n%b'
  ```
- 若历史提交中存在 Claude 署名或错误的作者邮箱，应改写历史（filter-repo / filter-branch）并同步远端，保持仓库贡献者身份一致。
