"""构建民法典 FAISS 向量库的检索层编排模块。

本模块读取已预处理的法条记录，调用 embedding 模型进行向量化，构建 FAISS index，
并持久化 index artifacts。它不解析原始文档、不运行问答，也不调用 LLM。
"""
from __future__ import annotations

import argparse
from pathlib import Path

from src.config import get_settings
from src.data.load_articles import load_articles
from src.retrieval.embedding_model import create_embedding_model
from src.retrieval.vectorstore import FaissVectorStoreManager, VectorStoreConfig


def build_vectorstore(
    source_articles_path: Path,
    index_path: Path,
    index_articles_path: Path,
    metadata_path: Path,
    model_name: str,
    normalize_embeddings: bool,
) -> int:
    """构建并持久化 FAISS 向量库。

    参数：
        source_articles_path: 预处理脚本输出的法条 JSON 路径。
        index_path: FAISS 二进制 index 输出路径。
        index_articles_path: 与 index 行对齐的法条 JSON 副本输出路径。
        metadata_path: 小型向量库元数据输出路径。
        model_name: SentenceTransformer 模型名或路径。
        normalize_embeddings: 向量写入 FAISS 前是否归一化。

    返回：
        已索引法条数量。

    异常：
        文件和数据校验错误会直接向上抛出，因为用缺失或非法法条数据构建向量库会导致
        后续引用证据不可靠。
    """
    articles = load_articles(source_articles_path)
    embedding_model = create_embedding_model(
        model_name=model_name,
        normalize_embeddings=normalize_embeddings,
    )
    manager = FaissVectorStoreManager(
        VectorStoreConfig(
            index_path=index_path,
            articles_path=index_articles_path,
            metadata_path=metadata_path,
        ),
        embedding_model=embedding_model,
    )
    store = manager.build(articles)
    manager.save(store)
    return len(articles)


def build_arg_parser() -> argparse.ArgumentParser:
    """创建向量库构建命令的命令行参数。"""
    parser = argparse.ArgumentParser(description="构建民法典法条 FAISS 向量库。")
    parser.add_argument("--articles", type=Path, default=None, help="预处理后的法条 JSON 文件路径。")
    parser.add_argument("--index", type=Path, default=None, help="FAISS index 输出路径。")
    parser.add_argument("--index-articles", type=Path, default=None, help="与 index 行对齐的法条 JSON 输出路径。")
    parser.add_argument("--metadata", type=Path, default=None, help="向量库元数据输出路径。")
    parser.add_argument("--model-name", type=str, default=None, help="要使用的 embedding 模型名称。")
    parser.add_argument("--no-normalize", action="store_true", help="关闭 embedding 归一化。")
    return parser


def main() -> None:
    """解析配置路径，并根据法条 JSON 构建向量库。"""
    args = build_arg_parser().parse_args()
    settings = get_settings()
    articles_path = args.articles or settings.resolve_path(settings.preprocess.output_json)
    index_path = args.index or settings.resolve_path(f"{settings.paths.vectorstore_dir}/civil_code.faiss")
    index_articles_path = args.index_articles or settings.resolve_path(f"{settings.paths.vectorstore_dir}/civil_code_articles.json")
    metadata_path = args.metadata or settings.resolve_path(f"{settings.paths.vectorstore_dir}/civil_code_metadata.json")
    model_name = args.model_name or settings.retrieval.embedding_model_name
    normalize_embeddings = not args.no_normalize and settings.retrieval.normalize_embeddings

    indexed_article_count = build_vectorstore(
        source_articles_path=articles_path,
        index_path=index_path,
        index_articles_path=index_articles_path,
        metadata_path=metadata_path,
        model_name=model_name,
        normalize_embeddings=normalize_embeddings,
    )
    print(f"已索引法条数量={indexed_article_count}")
    print(f"FAISS索引路径={index_path}")
    print(f"索引法条路径={index_articles_path}")
    print(f"元数据路径={metadata_path}")


if __name__ == "__main__":
    main()
