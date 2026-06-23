import sqlite3
conn = sqlite3.connect(r'C:\Users\aniru\RAG\ckb\stress_science\data.db')
rows = conn.execute('SELECT title, doc_type, parser_used FROM doc ORDER BY rowid').fetchall()
for r in rows:
    print(r)
conn.close()
