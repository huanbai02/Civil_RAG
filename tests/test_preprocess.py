from pathlib import Path

from src.data.preprocess_civil_code import preprocess_civil_code


def test_preprocess_outputs_expected_articles(tmp_path: Path):
    docx_path = Path('/home/huanbai/project/civil_code_rag/docs/中华人民共和国民法典_20200528.docx')
    output_json = tmp_path / 'civil_code_articles.json'
    output_csv = tmp_path / 'civil_code_articles.csv'

    articles = preprocess_civil_code(docx_path, output_json, output_csv)

    assert len(articles) == 1260
    assert output_json.exists()
    assert output_csv.exists()
    assert articles[0].article_number == '第一条'
    assert articles[-1].article_number == '第一千二百六十条'


def test_preprocess_key_articles_are_parsed_correctly():
    docx_path = Path('/home/huanbai/project/civil_code_rag/docs/中华人民共和国民法典_20200528.docx')
    articles = preprocess_civil_code(docx_path, Path('/tmp/civil_code_articles.json'), Path('/tmp/civil_code_articles.csv'))

    lookup = {article.article_number: article for article in articles}
    assert lookup['第一条'].article_number_int == 1
    assert lookup['第四百六十九条'].article_number_int == 469
    assert lookup['第一千二百六十条'].article_number_int == 1260
    assert '本法自2021年1月1日起施行' in lookup['第一千二百六十条'].article_text
