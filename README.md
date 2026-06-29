# 🤖 智能求职助手 (Smart Job Agent)

基于 **DeepSeek** 大模型与 **RAG** 技术的智能求职顾问，提供简历‑JD 匹配分析、经历优化重写与求职信生成等一站式服务。现已支持 **Streamlit Web 界面**，无需命令行即可交互使用。

## ✨ 功能特性

- 📄 **多格式简历解析** – 支持 PDF（含扫描件 OCR）、DOCX、TXT，智能切换多引擎提取
- 🔍 **JD 获取灵活** – 可读取本地 `jd.txt` 或通过 Tavily 联网搜索岗位描述
- 🖥️ **Streamlit 可视化 Demo** – 浏览器端上传简历、输入 JD，直接查看匹配报告与交互咨询
- 📊 **智能匹配分析** – 量化评分（0‑100），自动提取匹配/缺失技能、优势/不足，并给出具体修改建议
- ✏️ **经历定向重写** – 根据 JD 要求，自动重写项目/工作经历，加入量化成果与关键词
- ✉️ **求职信生成** – 基于简历亮点与 JD 要求，生成正式的中文求职信
- 🧠 **RAG 增强记忆** – 利用 Chroma 向量数据库存储简历与 JD 片段，确保建议有据可依
- 💬 **多轮对话式交互** – 在 Web 界面或终端中持续咨询，记住已修改内容，可随时提问

## 🛠 技术栈

| 组件 | 技术 |
|------|------|
| 大语言模型 | DeepSeek‑V3 / DeepSeek‑Chat (via LangChain) |
| 向量存储 | Chroma + HuggingFace Embeddings |
| Agent 框架 | LangGraph + MemorySaver |
| Web 界面 | Streamlit |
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
git clone https://github.com/942653/smart-job-agent.git
cd smart-job-agent
2. 安装依赖
bash
pip install -r requirements.txt
核心依赖列表（requirements.txt 已包含）：

text
streamlit
python-dotenv
PyMuPDF
python-docx
pdfplumber
pdf2image
pytesseract
Pillow
langchain
langchain-openai
langchain-community
langchain-huggingface
langchain-chroma
langchain-text-splitters
langgraph
pydantic
3. 配置环境变量
在项目根目录创建 .env 文件，填入你的 API 密钥：

dotenv
DEEPSEEK_API_KEY=sk-your-deepseek-api-key
DEEPSEEK_BASE_URL=https://api.deepseek.com     # 默认值，可省略
TAVILY_API_KEY=tvly-your-tavily-api-key        # 可选，用于联网搜索JD
⚠️ 若在国内使用 HuggingFace 模型，脚本已内置镜像加速（HF_ENDPOINT=https://hf-mirror.com），无需额外配置。

4. 运行 Web Demo
bash
streamlit run app.py
浏览器会自动打开 http://localhost:8501，你将看到可视化界面。

5. 命令行模式（原版）
如果不需要 Web 界面，也可以运行终端版脚本：

bash
python main.py
（请确保当前目录下有 resume.pdf/resume.docx 或按提示粘贴简历）

🖥️ Web 界面使用指南
左侧边栏 → 选择简历输入方式（上传文件 / 直接粘贴）

输入 JD → 手动粘贴岗位描述，或输入关键词点击“搜索 JD 并自动分析”

查看报告 → 右侧自动显示匹配度、技能对比、优势不足及修改建议

互动咨询 → 在右下聊天框输入指令，例如：

我的简历有哪些不足？

修改XX项目经历

生成求职信

🧩 项目结构
text
.
├── app.py                # Streamlit Web 界面入口
├── main.py               # 命令行版主程序（原 job_agent.py）
├── requirements.txt      # Python 依赖列表
├── README.md             # 本文件
├── .env                  # 环境变量配置（需自行创建，不提交）
├── hf_cache/             # HuggingFace 模型缓存（自动生成，已忽略）
├── chroma_db/            # Chroma 向量库持久化（自动生成，已忽略）
└── ... (resume 文件等)
❓ 常见问题
<details> <summary><b>Q: 简历 PDF 文字提取不完整怎么办？</b></summary>
程序已内置多引擎回退：PyMuPDF → pdfplumber → Tesseract OCR。

若仍不完整，可能是扫描件且未安装 OCR 依赖。请安装 pdf2image, pytesseract 及 Tesseract 中文包。

在 Web 界面中可直接粘贴简历文本，绕过解析问题。

</details><details> <summary><b>Q: 联网搜索 JD 后点击按钮却提示“请输入 JD”？</b></summary>
Web 版使用 st.session_state 持久化数据，请确保简历已提供，然后点击“搜索 JD 并自动分析”按钮。

若手动模式，需先输入 JD 再点击“开始分析”。

</details><details> <summary><b>Q: 模型响应慢或报错？</b></summary>
确认 .env 中的 DEEPSEEK_API_KEY 正确，且账户有可用额度。

国内网络建议保留 HF_ENDPOINT 镜像设置。

如使用 deepseek-chat 模型名报错，可尝试改为 deepseek-v3 或查阅官方文档更新模型名。

</details><details> <summary><b>Q: Streamlit 界面打不开或报错？</b></summary>
请确保在项目目录下运行 streamlit run app.py，不要用 python app.py。

检查是否安装了 streamlit：pip install streamlit。

</details>
📝 许可
本项目仅供学习和个人求职使用，如需商用请遵循依赖组件的许可证。DeepSeek API、Tavily API 的使用分别受其官方服务条款约束。