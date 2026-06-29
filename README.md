# 🤖 智能求职助手 (Smart Job Agent)

基于 **DeepSeek** 大模型与 **RAG** 技术的智能求职顾问，提供简历‑JD 匹配分析、经历优化重写与求职信生成等一站式服务。

## ✨ 功能特性

- 📄 **多格式简历解析** – 支持 PDF（含扫描件 OCR）、DOCX、TXT，智能切换多引擎提取
- 🔍 **JD 获取灵活** – 可读取本地 `jd.txt` 或通过 Tavily 联网搜索岗位描述
- 📊 **智能匹配分析** – 量化评分（0‑100），自动提取匹配/缺失技能、优势/不足，并给出具体修改建议
- ✏️ **经历定向重写** – 根据 JD 要求，自动重写项目/工作经历，加入量化成果与关键词
- ✉️ **求职信生成** – 基于简历亮点与 JD 要求，生成正式的中文求职信
- 🧠 **RAG 增强记忆** – 利用 Chroma 向量数据库存储简历与 JD 片段，确保建议有据可依
- 💬 **多轮对话式交互** – 支持持续咨询，记住已修改内容，可随时提问或退出

## 🛠 技术栈

| 组件 | 技术 |
|------|------|
| 大语言模型 | DeepSeek‑V3 / DeepSeek‑Chat (via LangChain) |
| 向量存储 | Chroma + HuggingFace Embeddings |
| Agent 框架 | LangGraph + MemorySaver |
| 文档解析 | PyMuPDF, python‑docx, pdfplumber, Tesseract OCR |
| 联网搜索 | Tavily Search API |
| 环境管理 | python‑dotenv |

## 📦 前置要求

- Python 3.10+
- DeepSeek API Key（[获取地址](https://platform.deepseek.com/)）
- （可选）Tavily API Key（用于联网搜索 JD）
- （可选）Tesseract OCR 引擎 + 中文语言包（用于解析扫描件 PDF）

### 安装 Tesseract OCR（如需扫描件支持）

- **Windows**: 下载安装 [UB‑Mannheim/tesseract](https://github.com/UB-Mannheim/tesseract/wiki)，安装时勾选 `Chinese (Simplified)` 语言包。
- **macOS**: `brew install tesseract && brew install tesseract-lang`
- **Linux (Ubuntu)**: `sudo apt install tesseract-ocr tesseract-ocr-chi-sim`

## 🚀 快速开始

### 1. 克隆仓库

```bash
git clone <your-repo-url>
cd smart-job-agent
2. 安装依赖

pip install -r requirements.txt

核心依赖列表（也可手动安装）：
python-dotenv PyMuPDF python-docx pdfplumber pdf2image pytesseract Pillow
langchain langchain-openai langchain-community langchain-huggingface
langchain-chroma langchain-text-splitters langgraph pydantic

3. 配置环境变量
在项目根目录创建 .env 文件，填入你的 API 密钥：
DEEPSEEK_API_KEY=sk-your-deepseek-api-key
DEEPSEEK_BASE_URL=https://api.deepseek.com     # 默认值，可省略
TAVILY_API_KEY=tvly-your-tavily-api-key        # 可选，用于联网搜索JD
⚠️ 若在国内使用 HuggingFace 模型，脚本已内置镜像加速（HF_ENDPOINT=https://hf-mirror.com），无需额外配置。

4. 准备简历与 JD
简历：将文件命名为 resume.pdf、resume.docx 或 resume.txt 置于项目目录下，或启动后选择手动粘贴。

JD（岗位描述）：

方式一：在目录下创建 jd.txt，直接写入 JD 内容。

方式二：启动后选择使用 Tavily 联网搜索（需 API Key）。

方式三：启动后手动输入 JD 文本。

5. 运行
python job_agent.py

程序会依次引导你选择简历输入方式、JD 获取方式，完成后自动进行初始匹配分析，然后进入交互循环。

🗣 交互命令示例
启动后，你可以在提示符 👤 你: 后输入以下指令：

输入示例	                功能
我的简历有哪些不足？	  让 Agent 根据分析结果给出短板
修改 XX 项目经历	     针对指定经历生成优化版描述
生成求职信	             自动生成一封正式求职信
退出 或 结束	         退出程序
Agent 会在每个指令后给出专业建议，并在生成求职信或修改经历时打印详细结果。


项目结构
.
├── job_agent.py          # 主程序（全部代码）
├── .env                  # 环境变量配置（需自行创建）
├── requirements.txt      # Python 依赖列表
├── README.md             # 本文件
├── resume.pdf            # 简历文件（示例，用户准备）
├── jd.txt                # 岗位描述（可选）
└── chroma_db/            # 向量数据库持久化目录（自动生成）
❓ 常见问题
<details> <summary><b>Q: 简历 PDF 文字提取不完整怎么办？</b></summary>
程序已内置多引擎回退：PyMuPDF → pdfplumber → Tesseract OCR。

若仍不完整，可能是扫描件且未安装 OCR 依赖。请安装 pdf2image, pytesseract 及 Tesseract 中文包。

也可以在程序提示时手动粘贴简历全文（推荐 .txt 文件）。

</details><details> <summary><b>Q: 模型响应慢或报错？</b></summary>
确认 .env 中的 DEEPSEEK_API_KEY 正确，且账户有可用额度。

国内网络建议保留 HF_ENDPOINT 镜像设置。

如使用 deepseek-chat 模型名报错，可尝试改为 deepseek-v3 或查阅官方文档更新模型名。

</details><details> <summary><b>Q: Tavily 搜索无结果或错误？</b></summary>
检查 TAVILY_API_KEY 是否有效（免费额度每月 1000 次）。

搜索关键词建议加上公司名或具体岗位，如 “AI 应用开发 字节跳动”。

若仍失败，程序会要求手动输入 JD，不影响使用。

</details><details> <summary><b>Q: 如何让分析更准确？</b></summary>
确保简历内容详尽（项目经历、技能、成果量化）。

JD 文本应包含明确的技术栈、职责和要求。

向量检索的结果会作为上下文补充，保留完整文本可获得更全面的分析。

</details>
📝 许可
本项目仅供学习和个人求职使用，如需商用请遵循依赖组件的许可证。DeepSeek API、Tavily API 的使用分别受其官方服务条款约束。