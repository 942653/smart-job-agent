import os
import json
import re
import tempfile
from typing import List, Optional
import streamlit as st
from dotenv import load_dotenv

# 必须最先设置环境变量
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
load_dotenv()

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

if not DEEPSEEK_API_KEY:
    raise ValueError("请在 .env 中设置 DEEPSEEK_API_KEY")

# ================== 导入相关库 ==================
import docx
import fitz
from langchain_openai import ChatOpenAI
from langchain_community.tools import TavilySearchResults
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from pydantic import BaseModel, Field

# ================== Pydantic 模型 ==================
class MatchAnalysis(BaseModel):
    match_score: int = Field(description="匹配度百分比，0-100")
    matched_skills: List[str] = Field(description="简历中与JD匹配的技能")
    missing_skills: List[str] = Field(description="JD要求但简历缺失的技能")
    strengths: List[str] = Field(description="简历优势")
    weaknesses: List[str] = Field(description="简历待改进处")
    suggestions: List[str] = Field(description="具体修改建议，每条针对一段经历")

class ModifiedSection(BaseModel):
    original: str = Field(description="原始经历描述")
    modified: str = Field(description="修改后的经历描述")
    reason: str = Field(description="修改原因")

class CoverLetter(BaseModel):
    subject: str = Field(description="求职信标题")
    body: str = Field(description="求职信正文")

# ================== 提示词 ==================
SYSTEM_PROMPT = """你是专业的求职顾问 Agent。核心原则：
1. 必须基于提供的【简历片段】和【JD片段】给出建议，不编造信息。
2. 所有分析要量化（如匹配度分数），并给出可操作的重写方案。
3. 多轮对话中记住用户已修改的内容，不要重复建议。
"""

ANALYZE_PROMPT = """
请分析以下简历与岗位JD的匹配情况，严格按照 JSON 格式输出。
请全面阅读简历全文，包括所有项目经历、实习、证书、技能等，不要遗漏末尾部分。

【简历全文】：
{resume_summary}

【JD全文】：
{jd_summary}

【关键技能补充】：
{extra_context}

输出格式（Pydantic MatchAnalysis）：
{{
  "match_score": 整数,
  "matched_skills": ["技能1", ...],
  "missing_skills": ["缺失技能1", ...],
  "strengths": ["优势1", ...],
  "weaknesses": ["不足1", ...],
  "suggestions": ["具体修改建议1", ...]
}}
"""

MODIFY_PROMPT = """
用户希望修改以下经历描述，使其更贴合 JD 要求。

【原始经历】：
{original}

【JD 相关要求】（从向量库检索）：
{jd_context}

请重写这段经历，要求：
1. 使用JD中的关键词
2. 量化成果（如：提升30%性能）
3. 突出与JD最相关的职责

输出 JSON：
{{
  "original": "...",
  "modified": "...",
  "reason": "..."
}}
"""

COVER_LETTER_PROMPT = """
基于以下信息生成一封正式的求职信（中文，400字左右）：

【简历亮点】：
{highlights}

【JD 核心要求】：
{jd_requirements}

【用户已修改的经历】：
{modified_sections}

输出 JSON：
{{
  "subject": "求职信标题",
  "body": "正文（称呼、自我介绍、匹配点、结尾敬语）"
}}
"""

# ================== 文档解析 ==================
def extract_text_from_pdf(file_path: str) -> str:
    text = ""
    # 策略1：PyMuPDF
    try:
        doc = fitz.open(file_path)
        for page in doc:
            text += page.get_text()
        doc.close()
        if len(text.strip()) > 100:
            return text
    except Exception as e:
        st.warning(f"PyMuPDF 提取失败: {e}")

    # 策略2：pdfplumber
    try:
        import pdfplumber
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        if len(text.strip()) > 100:
            return text
    except ImportError:
        st.warning("未安装 pdfplumber，跳过")
    except Exception as e:
        st.warning(f"pdfplumber 提取失败: {e}")

    # 策略3：OCR
    try:
        from pdf2image import convert_from_path
        from PIL import ImageFilter
        import pytesseract
        images = convert_from_path(file_path, dpi=400)
        for img in images:
            img = img.convert('L')
            img = img.filter(ImageFilter.SHARPEN)
            text += pytesseract.image_to_string(img, lang='chi_sim+eng', config='--psm 6')
        if len(text.strip()) > 100:
            return text
    except ImportError:
        st.warning("未安装 OCR 依赖，跳过。可执行: pip install pdf2image pytesseract Pillow")
    except Exception as e:
        st.warning(f"OCR 提取失败: {e}")
    return text.strip()

def load_resume(file_path: str) -> str:
    ext = os.path.splitext(file_path)[1].lower()
    if ext == '.pdf':
        return extract_text_from_pdf(file_path)
    elif ext == '.docx':
        doc = docx.Document(file_path)
        return "\n".join([p.text for p in doc.paragraphs])
    elif ext == '.txt':
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()
    else:
        raise ValueError("仅支持 .pdf、.docx 或 .txt 格式")

# ================== Tavily 搜索 ==================
def fetch_jd_from_tavily(query: str) -> str:
    if not TAVILY_API_KEY:
        return ""
    try:
        tavily = TavilySearchResults(api_key=TAVILY_API_KEY, max_results=3, search_depth="advanced")
        results = tavily.invoke({"query": query})
        if not results:
            return ""
        combined_text = ""
        for i, res in enumerate(results):
            content = res.get("content", "")
            if content:
                combined_text += f"【来源{i+1}】{content}\n\n"
        return combined_text
    except Exception as e:
        st.error(f"Tavily 搜索出错: {e}")
        return ""

# ================== 向量存储 ==================
class ResumeJDVectorStore:
    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True},
            cache_folder="./hf_cache"
        )
        self.vectorstore = None

    def build(self, resume_text: str, jd_text: str):
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500, chunk_overlap=50,
            separators=["\n\n", "\n", "。", "，", " ", ""]
        )
        resume_chunks = splitter.split_text(resume_text)
        jd_chunks = splitter.split_text(jd_text)
        all_chunks = [f"[简历] {c}" for c in resume_chunks] + [f"[JD] {c}" for c in jd_chunks]
        self.vectorstore = Chroma.from_texts(
            texts=all_chunks,
            embedding=self.embeddings,
            persist_directory="./chroma_db_demo"
        )

    def retrieve(self, query: str, k: int = 4) -> list:
        if not self.vectorstore:
            return []
        docs = self.vectorstore.similarity_search(query, k=k)
        return [doc.page_content for doc in docs]

# ================== Agent 主类 ==================
class JobAgent:
    def __init__(self, resume_text: str, jd_text: str):
        self.llm = ChatOpenAI(
            model="deepseek-chat",
            api_key=DEEPSEEK_API_KEY,
            base_url=DEEPSEEK_BASE_URL,
            temperature=0.3
        )
        self.resume_text = resume_text
        self.jd_text = jd_text
        self.vector_store = ResumeJDVectorStore()
        self.vector_store.build(resume_text, jd_text)
        self.initial_analysis = self._run_initial_analysis()
        self.modified_sections = []
        self.cover_letter = None
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        self.graph = self._build_graph()
        self.memory = MemorySaver()
        self.app = self.graph.compile(checkpointer=self.memory)
        self.thread_id = "demo_session"
        self.config = {"configurable": {"thread_id": self.thread_id}}

    def _build_graph(self):
        builder = StateGraph(dict)
        builder.add_node("chat", self._chat_node)
        builder.add_node("modify", self._modify_node)
        builder.add_node("generate_cover", self._cover_node)
        builder.set_entry_point("chat")
        builder.add_conditional_edges(
            "chat",
            self._route,
            {"modify": "modify", "cover": "generate_cover", "end": END}
        )
        builder.add_edge("modify", END)
        builder.add_edge("generate_cover", END)
        return builder

    def _route(self, state):
        query = state.get("current_query", "").lower()
        if any(w in query for w in ["退出", "结束", "完成", "没问题了", "谢谢"]):
            return "end"
        elif "修改" in query or "重写" in query:
            return "modify"
        elif "求职信" in query or "cover" in query:
            return "cover"
        else:
            return "end"

    def _run_initial_analysis(self):
        resume_summary = self.resume_text
        jd_summary = self.jd_text
        extra_context = "\n".join(self.vector_store.retrieve("核心技能 必备要求", k=3))
        prompt = ANALYZE_PROMPT.format(
            resume_summary=resume_summary,
            jd_summary=jd_summary,
            extra_context=extra_context
        )
        response = self.llm.invoke(prompt)
        try:
            match = re.search(r'\{.*\}', response.content, re.DOTALL)
            if match:
                return json.loads(match.group())
            else:
                return json.loads(response.content)
        except:
            return {"match_score": 70, "suggestions": ["分析失败，请重试"]}

    def _chat_node(self, state):
        user_query = state.get("current_query", "")
        context = self.vector_store.retrieve(user_query, k=3)
        context_str = "\n".join(context)
        chat_prompt = f"""基于以下上下文回答用户问题：
上下文：{context_str}
用户问题：{user_query}
请给出专业、简洁的建议。"""
        response = self.llm.invoke(chat_prompt)
        state.setdefault("messages", []).append({"role": "user", "content": user_query})
        state["messages"].append({"role": "assistant", "content": response.content})
        return state

    def _modify_node(self, state):
        user_query = state.get("current_query", "")
        search_key = user_query.replace("修改", "").replace("重写", "").strip() or "项目经历"
        related = self.vector_store.retrieve(search_key, k=2)
        resume_chunks = [c for c in related if c.startswith("[简历]")]
        original = resume_chunks[0].replace("[简历] ", "") if resume_chunks else self.resume_text[:1500]
        jd_context = "\n".join(self.vector_store.retrieve("岗位职责和技能要求", k=2))
        prompt = MODIFY_PROMPT.format(original=original, jd_context=jd_context)
        response = self.llm.invoke(prompt)
        try:
            match = re.search(r'\{.*\}', response.content, re.DOTALL)
            mod = json.loads(match.group()) if match else json.loads(response.content)
        except:
            mod = {"original": "", "modified": "修改失败", "reason": "解析错误"}
        state.setdefault("modified_sections", []).append(mod)
        return state

    def _cover_node(self, state):
        highlights = "\n".join(self.vector_store.retrieve("项目成果", k=2))
        jd_req = "\n".join(self.vector_store.retrieve("任职要求", k=2))
        prompt = COVER_LETTER_PROMPT.format(
            highlights=highlights,
            jd_requirements=jd_req,
            modified_sections=json.dumps(self.modified_sections, ensure_ascii=False)
        )
        response = self.llm.invoke(prompt)
        try:
            match = re.search(r'\{.*\}', response.content, re.DOTALL)
            cover = json.loads(match.group()) if match else json.loads(response.content)
        except:
            cover = {"subject": "生成失败", "body": "请重试"}
        state["cover_letter"] = cover
        return state

    def run_query(self, query: str):
        initial_state = {
            "resume_text": self.resume_text,
            "jd_text": self.jd_text,
            "analysis": self.initial_analysis,
            "modified_sections": self.modified_sections,
            "cover_letter": self.cover_letter,
            "messages": self.messages,
            "current_query": query
        }
        result = self.app.invoke(initial_state, self.config)
        self.modified_sections = result.get("modified_sections", [])
        self.cover_letter = result.get("cover_letter")
        self.messages = result.get("messages", [])
        return result

# ================== Streamlit 界面 ==================
st.set_page_config(page_title="智能求职助手 Demo", layout="wide")
st.title("🤖 智能求职助手 (DeepSeek + RAG)")

# 初始化 session_state
if "agent" not in st.session_state:
    st.session_state.agent = None
if "analysis" not in st.session_state:
    st.session_state.analysis = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "resume_text" not in st.session_state:
    st.session_state.resume_text = ""
if "jd_text" not in st.session_state:
    st.session_state.jd_text = ""

# ================== 侧边栏：输入简历与JD ==================
with st.sidebar:
    st.header("📥 输入信息")

    # ------ 简历部分 ------
    input_mode = st.radio("简历输入方式", ["上传文件", "直接粘贴"])

    if input_mode == "上传文件":
        uploaded_file = st.file_uploader("选择简历文件", type=["pdf", "docx", "txt"])
        if uploaded_file is not None:
            with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp:
                tmp.write(uploaded_file.getvalue())
                tmp_path = tmp.name
            try:
                st.session_state.resume_text = load_resume(tmp_path)
                st.success(f"已提取 {len(st.session_state.resume_text)} 个字符")
            except Exception as e:
                st.error(f"文件解析失败: {e}")
    else:
        resume_paste = st.text_area("粘贴简历全文", value=st.session_state.resume_text, height=200)
        if resume_paste != st.session_state.resume_text:
            st.session_state.resume_text = resume_paste

    # ------ JD 部分 ------
    jd_option = st.radio("JD 输入方式", ["手动输入", "联网搜索"])

    if jd_option == "手动输入":
        jd_manual = st.text_area("输入岗位 JD 文本", value=st.session_state.jd_text, height=200)
        if jd_manual != st.session_state.jd_text:
            st.session_state.jd_text = jd_manual

        analyze_disabled = (not st.session_state.resume_text or not st.session_state.jd_text)
        if st.button("开始分析", type="primary", disabled=analyze_disabled):
            with st.spinner("Agent 分析中，请稍候..."):
                agent = JobAgent(st.session_state.resume_text, st.session_state.jd_text)
                st.session_state.agent = agent
                st.session_state.analysis = agent.initial_analysis
                st.session_state.chat_history = []
            st.success("分析完成！")

    else:  # 联网搜索
        search_query = st.text_input("搜索关键词（如：AI应用开发 字节跳动）")
        search_clicked = st.button("搜索 JD 并自动分析",
                                   type="primary",
                                   disabled=(not st.session_state.resume_text or not search_query))

        if search_clicked:
            with st.spinner("联网搜索 JD 中..."):
                result = fetch_jd_from_tavily(search_query)
            if not result:
                st.error("未获取到 JD，请重试或手动输入")
            else:
                st.session_state.jd_text = result
                st.success(f"已获取 JD（{len(result)} 字符），正在分析...")
                # 自动执行分析
                with st.spinner("Agent 分析中，请稍候..."):
                    agent = JobAgent(st.session_state.resume_text, st.session_state.jd_text)
                    st.session_state.agent = agent
                    st.session_state.analysis = agent.initial_analysis
                    st.session_state.chat_history = []
                st.success("分析完成！")

        # 额外提供一个按钮，方便用户修改简历后重新分析
        analyze_disabled = (not st.session_state.resume_text or not st.session_state.jd_text)
        if st.button("重新分析", disabled=analyze_disabled):
            with st.spinner("Agent 分析中，请稍候..."):
                agent = JobAgent(st.session_state.resume_text, st.session_state.jd_text)
                st.session_state.agent = agent
                st.session_state.analysis = agent.initial_analysis
                st.session_state.chat_history = []
            st.success("分析完成！")

# ================== 主界面 ==================
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📊 匹配分析报告")
    if st.session_state.analysis:
        analysis = st.session_state.analysis
        st.metric("匹配度", f"{analysis.get('match_score', '?')}%")
        st.markdown("**✅ 匹配技能**")
        st.write(analysis.get("matched_skills", []))
        st.markdown("**❌ 缺失技能**")
        st.write(analysis.get("missing_skills", []))
        st.markdown("**💪 优势**")
        st.write(analysis.get("strengths", []))
        st.markdown("**⚠️ 不足**")
        st.write(analysis.get("weaknesses", []))
        st.markdown("**📝 修改建议**")
        for s in analysis.get("suggestions", []):
            st.info(s)
    else:
        st.info("请先在侧边栏提供简历和 JD，然后点击分析按钮")

with col2:
    st.subheader("💬 互动咨询")
    chat_container = st.container()
    with chat_container:
        for msg in st.session_state.chat_history:
            if msg["role"] == "user":
                st.markdown(f"**🧑 你：** {msg['content']}")
            else:
                st.markdown(f"**🤖 Agent：** {msg['content']}")

    if st.session_state.agent is not None:
        query = st.chat_input("输入指令（如：修改XX项目、生成求职信）")
        if query:
            st.session_state.chat_history.append({"role": "user", "content": query})
            with st.spinner("思考中..."):
                result = st.session_state.agent.run_query(query)
                # 根据指令类型显示不同回复
                if any(w in query for w in ["修改", "重写"]):
                    mods = st.session_state.agent.modified_sections
                    if mods:
                        last = mods[-1]
                        reply = f"✏️ **修改建议**\n\n**原句：** {last.get('original')}\n\n**改写：** {last.get('modified')}\n\n**原因：** {last.get('reason')}"
                    else:
                        reply = "修改生成失败"
                elif "求职信" in query or "cover" in query.lower():
                    cover = st.session_state.agent.cover_letter
                    if cover:
                        reply = f"✉️ **{cover.get('subject', '求职信')}**\n\n{cover.get('body', '')}"
                    else:
                        reply = "求职信生成失败"
                else:
                    msgs = result.get("messages", [])
                    if msgs:
                        reply = msgs[-1]["content"]
                    else:
                        reply = "已处理完毕。"
                st.session_state.chat_history.append({"role": "assistant", "content": reply})
                st.rerun()