import os
import json
import re
import ssl
from typing import TypedDict, List, Optional
from dotenv import load_dotenv

# 临时解决 SSL 证书问题（仅测试环境）
ssl._create_default_https_context = ssl._create_unverified_context

# 设置 Hugging Face 镜像加速（国内用户）
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# ==================== 1. 加载环境变量 ====================
load_dotenv()
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

if not DEEPSEEK_API_KEY:
    raise ValueError("请在 .env 中设置 DEEPSEEK_API_KEY")

# ==================== 2. 第三方库导入 ====================
import docx
import fitz  # pymupdf

from langchain_openai import ChatOpenAI
from langchain_community.tools import TavilySearchResults
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from pydantic import BaseModel, Field

# ==================== 3. Pydantic 结构化输出模型 ====================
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

# ==================== 4. 提示词模板 ====================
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

# ==================== 5. 增强版 PDF 文档解析 ====================
def extract_text_from_pdf(file_path: str) -> str:
    """多策略提取 PDF 文本，确保完整度"""
    text = ""

    # 策略 1：PyMuPDF（速度快，适合常规文本 PDF）
    try:
        doc = fitz.open(file_path)
        for page in doc:
            text += page.get_text()
        doc.close()
        if len(text.strip()) > 100:
            return text
    except Exception as e:
        print(f"PyMuPDF 提取失败: {e}")

    # 策略 2：pdfplumber（对列布局、表格友好）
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
        print("未安装 pdfplumber，跳过。可执行: pip install pdfplumber")
    except Exception as e:
        print(f"pdfplumber 提取失败: {e}")

    # 策略 3：OCR（增强版：高 DPI、灰度锐化、自动页面分割）
    try:
        from pdf2image import convert_from_path
        from PIL import ImageFilter
        import pytesseract
        images = convert_from_path(file_path, dpi=400)
        for img in images:
            img = img.convert('L')                # 转灰度
            img = img.filter(ImageFilter.SHARPEN) # 锐化
            text += pytesseract.image_to_string(
                img,
                lang='chi_sim+eng',
                config='--psm 6 -c tessedit_write_images=false'
            )
        if len(text.strip()) > 100:
            return text
    except ImportError:
        print("未安装 OCR 依赖，跳过。可执行: pip install pdf2image pytesseract Pillow")
    except Exception as e:
        print(f"OCR 提取失败: {e}")

    return text.strip()


def load_resume(file_path: str) -> str:
    ext = os.path.splitext(file_path)[1].lower()
    if ext == '.pdf':
        text = extract_text_from_pdf(file_path)
        if len(text.strip()) < 50:
            print("⚠️ 简历文本极短，可能是扫描件且 OCR 未启用。将提示手动输入。")
        return text
    elif ext == '.docx':
        doc = docx.Document(file_path)
        return "\n".join([p.text for p in doc.paragraphs])
    elif ext == '.txt':
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()
    else:
        raise ValueError("仅支持 .pdf、.docx 或 .txt 格式")

# ==================== 6. Tavily 联网搜索 JD ====================
def fetch_jd_from_tavily(query: str) -> str:
    if not TAVILY_API_KEY:
        print("⚠️ 未设置 TAVILY_API_KEY，无法联网搜索。请手动提供 JD 文本。")
        return ""
    try:
        tavily = TavilySearchResults(
            api_key=TAVILY_API_KEY,
            max_results=3,
            search_depth="advanced"
        )
        print(f"🔍 正在搜索: {query} ...")
        results = tavily.invoke({"query": query})
        if not results:
            print("❌ 未搜索到相关岗位信息")
            return ""
        combined_text = ""
        for i, res in enumerate(results):
            content = res.get("content", "")
            url = res.get("url", "")
            if content:
                combined_text += f"【来源 {i+1}】{url}\n{content}\n\n"
        if not combined_text:
            print("⚠️ 搜索结果中无有效文本内容")
            return ""
        print(f"✅ 成功获取 {len(results)} 条相关结果，共 {len(combined_text)} 字符")
        return combined_text
    except Exception as e:
        print(f"❌ Tavily 搜索出错: {e}")
        return ""

# ==================== 7. 向量存储（RAG 引擎）====================
class ResumeJDVectorStore:
    def __init__(self, persist_dir: str = "./chroma_db"):
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True},
            cache_folder="./hf_cache"
        )
        self.persist_dir = persist_dir
        self.vectorstore = None

    def build_from_texts(self, resume_text: str, jd_text: str):
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            separators=["\n\n", "\n", "。", "，", " ", ""]
        )
        resume_chunks = splitter.split_text(resume_text)
        jd_chunks = splitter.split_text(jd_text)
        
        all_chunks = (
            [f"[简历] {chunk}" for chunk in resume_chunks] +
            [f"[JD] {chunk}" for chunk in jd_chunks]
        )
        
        self.vectorstore = Chroma.from_texts(
            texts=all_chunks,
            embedding=self.embeddings,
            persist_directory=self.persist_dir
        )
        return self

    def retrieve(self, query: str, k: int = 4) -> list:
        if not self.vectorstore:
            return []
        docs = self.vectorstore.similarity_search(query, k=k)
        return [doc.page_content for doc in docs]

# ==================== 8. LangGraph Agent 主类 ====================
class AgentState(TypedDict):
    resume_text: str
    jd_text: str
    analysis: Optional[dict]
    modified_sections: List[dict]
    cover_letter: Optional[dict]
    messages: List[dict]
    current_query: str

class JobAgent:
    def __init__(self, resume_source, jd_text: str):
        """
        resume_source: 可以是文件路径（str），也可以是纯文本字符串。
        """
        self.llm = ChatOpenAI(
            model="deepseek-v4-flash",   # 请根据 DeepSeek 官方文档调整模型名
            api_key=DEEPSEEK_API_KEY,
            base_url=DEEPSEEK_BASE_URL,
            temperature=0.2
        )
        # 判断是文件路径还是直接文本
        if isinstance(resume_source, str) and os.path.exists(resume_source):
            self.resume_text = load_resume(resume_source)
            print(f"📄 从文件加载简历，字符数：{len(self.resume_text)}")
        else:
            self.resume_text = resume_source
            print(f"📄 接收直接粘贴的简历，字符数：{len(self.resume_text)}")

        # 若简历仍然过短，再给一次手动粘贴机会
        if len(self.resume_text) < 200:
            print("⚠️ 简历内容过短，可能解析不完整。")
            manual = input("是否手动粘贴简历全文？(直接回车跳过): ").strip()
            if manual:
                self.resume_text = manual
                print(f"✅ 已更新简历文本，长度：{len(self.resume_text)}")

        self.jd_text = jd_text

        self.vector_store = ResumeJDVectorStore()
        self.vector_store.build_from_texts(self.resume_text, self.jd_text)

        try:
            self.initial_analysis = self._run_initial_analysis()
        except Exception as e:
            print(f"⚠️ 初始分析失败: {e}")
            self.initial_analysis = {
                "match_score": 50,
                "suggestions": ["请稍后咨询Agent"]
            }

        self.initial_state: AgentState = {
            "resume_text": self.resume_text,
            "jd_text": self.jd_text,
            "analysis": self.initial_analysis,
            "modified_sections": [],
            "cover_letter": None,
            "messages": [{"role": "system", "content": SYSTEM_PROMPT}],
            "current_query": ""
        }

        self.graph = self._build_graph()
        self.memory = MemorySaver()
        self.app = self.graph.compile(checkpointer=self.memory)
        self.thread_id = "user_session_1"
        self.config = {
            "recursion_limit": 10,
            "configurable": {"thread_id": self.thread_id}
        }

    def _build_graph(self):
        builder = StateGraph(AgentState)
        builder.add_node("chat", self._chat_node)
        builder.add_node("modify", self._modify_node)
        builder.add_node("generate_cover", self._cover_node)

        builder.set_entry_point("chat")
        builder.add_conditional_edges(
            "chat",
            self._route,
            {
                "modify": "modify",
                "cover": "generate_cover",
                "end": END
            }
        )
        builder.add_edge("modify", END)
        builder.add_edge("generate_cover", END)
        return builder

    def _route(self, state: AgentState):
        query = state.get("current_query", "").lower()
        if any(word in query for word in ["退出", "结束", "完成", "没问题了", "谢谢"]):
            return "end"
        elif "修改" in query or "重写" in query:
            return "modify"
        elif "求职信" in query or "cover" in query:
            return "cover"
        else:
            return "end"

    def _run_initial_analysis(self) -> dict:
        print("\n🤖 [Agent] 正在分析匹配度...")
        # 使用完整简历和JD，不截断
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
                analysis = json.loads(match.group())
            else:
                analysis = json.loads(response.content)
        except Exception as e:
            print(f"⚠️ 解析分析结果失败: {e}")
            analysis = {"match_score": 70, "suggestions": ["请查看详细分析"]}

        print(f"✅ 匹配度: {analysis.get('match_score')}%")
        if analysis.get('suggestions'):
            print("📌 建议：", analysis['suggestions'][0] if analysis['suggestions'] else "无")
        return analysis

    def _chat_node(self, state: AgentState):
        user_query = state.get("current_query", "")
        if not user_query:
            return state
        context = self.vector_store.retrieve(user_query, k=3)
        context_str = "\n".join(context)
        chat_prompt = f"""基于以下上下文回答用户问题：
上下文：
{context_str}

用户问题：{user_query}
请给出专业、简洁的建议。
"""
        response = self.llm.invoke(chat_prompt)
        state["messages"].append({"role": "user", "content": user_query})
        state["messages"].append({"role": "assistant", "content": response.content})
        print(f"\n🤖 Agent: {response.content}")
        return state

    def _modify_node(self, state: AgentState):
        user_query = state.get("current_query", "")
        search_key = user_query.replace("修改", "").replace("重写", "").strip()
        if not search_key:
            search_key = "项目经历"
        related_chunks = self.vector_store.retrieve(search_key, k=2)
        resume_chunks = [chunk for chunk in related_chunks if chunk.startswith("[简历]")]
        if not resume_chunks:
            # 回退范围扩大到1500字符
            original = state["resume_text"][:1500]
        else:
            original = resume_chunks[0].replace("[简历] ", "")
        jd_context = "\n".join(self.vector_store.retrieve("岗位职责和技能要求", k=2))
        prompt = MODIFY_PROMPT.format(original=original, jd_context=jd_context)
        response = self.llm.invoke(prompt)
        try:
            match = re.search(r'\{.*\}', response.content, re.DOTALL)
            if match:
                mod = json.loads(match.group())
            else:
                mod = json.loads(response.content)
            state["modified_sections"].append(mod)
            print(f"\n✏️ 修改建议：")
            print(f"  原: {mod['original']}")
            print(f"  新: {mod['modified']}")
            print(f"  原因: {mod['reason']}")
        except Exception as e:
            print(f"⚠️ 修改解析失败: {e}")
            print(f"原始返回: {response.content}")
        return state

    def _cover_node(self, state: AgentState):
        print("\n📝 [Agent] 生成求职信...")
        highlights = "\n".join(self.vector_store.retrieve("项目成果", k=2))
        jd_req = "\n".join(self.vector_store.retrieve("任职要求", k=2))
        prompt = COVER_LETTER_PROMPT.format(
            highlights=highlights,
            jd_requirements=jd_req,
            modified_sections=json.dumps(state["modified_sections"], ensure_ascii=False)
        )
        response = self.llm.invoke(prompt)
        try:
            match = re.search(r'\{.*\}', response.content, re.DOTALL)
            if match:
                cover = json.loads(match.group())
            else:
                cover = json.loads(response.content)
            state["cover_letter"] = cover
            print(f"\n✉️ 求职信标题: {cover['subject']}")
            print(f"正文:\n{cover['body']}")
        except Exception as e:
            print(f"⚠️ 求职信生成失败: {e}")
        return state

    def run(self):
        print("=" * 60)
        print("💼 智能求职助手 (DeepSeek + RAG + Tavily)")
        print("命令示例：")
        print("  - 直接输入问题咨询（如：我的简历有哪些不足？）")
        print("  - 输入“修改XXX项目” 来重写经历")
        print("  - 输入“生成求职信”")
        print("  - 输入“退出”结束")
        print("=" * 60)
        print("💡 初始匹配度分析已在启动时完成。")

        current_state = self.initial_state.copy()

        while True:
            user_input = input("\n👤 你: ").strip()
            if not user_input:
                continue
            if user_input.lower() in ["退出", "exit", "结束"]:
                print("👋 再见，祝你求职顺利！")
                break

            current_state["current_query"] = user_input
            try:
                result = self.app.invoke(current_state, self.config)
                current_state = result
            except Exception as e:
                print(f"⚠️ 处理出错: {e}")

# ==================== 9. 主入口 ====================
def main():
    # 检查是否有 resume 文件
    RESUME_PATH = "resume.pdf"
    has_file = os.path.exists(RESUME_PATH)
    # 也支持 resume.docx 和 resume.txt
    for alt in ["resume.docx", "resume.txt"]:
        if os.path.exists(alt) and not has_file:
            RESUME_PATH = alt
            has_file = True

    resume_source = ""
    if has_file:
        use_file = input(f"检测到 {RESUME_PATH}，是否使用该文件？(y/n，n则手动粘贴): ").strip().lower()
        if use_file == 'y':
            resume_source = RESUME_PATH
        else:
            has_file = False

    if not has_file:
        print("请粘贴简历全文（支持多行，以单独一行 END 结束输入）：")
        lines = []
        while True:
            line = input()
            if line.strip() == 'END':
                break
            lines.append(line)
        resume_source = '\n'.join(lines)
        print(f"✅ 已接收简历文本，长度：{len(resume_source)}")

    # 获取 JD 文本
    jd_text = ""
    if os.path.exists("jd.txt"):
        with open("jd.txt", "r", encoding="utf-8") as f:
            jd_text = f.read()
        print("✅ 已加载本地 jd.txt")
    else:
        choice = input("未找到本地 jd.txt，是否使用 Tavily 联网搜索岗位？(y/n): ").strip().lower()
        if choice == 'y':
            query = input("请输入岗位搜索关键词（如：AI应用开发 字节跳动）: ").strip()
            if query:
                jd_text = fetch_jd_from_tavily(query)
                if not jd_text:
                    print("⚠️ 联网获取失败，请手动输入 JD 文本。")
                    jd_text = ""
            else:
                print("⚠️ 未输入关键词。")
        if not jd_text:
            print("请手动输入 JD 文本（以空行结束）：")
            lines = []
            while True:
                line = input()
                if line == "":
                    break
                lines.append(line)
            jd_text = "\n".join(lines)

    if not jd_text:
        print("❌ 未获取到 JD 文本，程序退出")
        return

    agent = JobAgent(resume_source, jd_text)
    agent.run()

if __name__ == "__main__":
    main()