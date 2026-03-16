import pandas as pd
import sqlite3
import os

def build_olist_db():
    conn = sqlite3.connect('olist.db')
    
    # Lista exata dos seus arquivos
    csv_files = [
        'olist_customers_dataset.csv',
        'olist_geolocation_dataset.csv',
        'olist_order_items_dataset.csv',
        'olist_order_payments_dataset.csv',
        'olist_order_reviews_dataset.csv',
        'olist_orders_dataset.csv',
        'olist_products_dataset.csv',
        'olist_sellers_dataset.csv',
        'product_category_name_translation.csv'
    ]

    for file in csv_files:
        if os.path.exists(file):
            # Limpeza do nome da tabela:
            # 1. Remove .csv
            # 2. Remove 'olist_' e '_dataset' para ficar simples
            table_name = file.replace('.csv', '').replace('olist_', '').replace('_dataset', '')
            
            print(f"📦 Importando {file} para a tabela '{table_name}'...")
            
            df = pd.read_csv(file)
            
            # Converte colunas de data automaticamente
            for col in df.columns:
                if 'date' in col or 'timestamp' in col:
                    df[col] = pd.to_datetime(df[col], errors='coerce')
            
            df.to_sql(table_name, conn, if_exists='replace', index=False)
        else:
            print(f"⚠️ Arquivo não encontrado: {file}")

    conn.close()
    print("\n✅ Sucesso! Arquivo 'olist.db' recriado com nomes limpos.")

if __name__ == "__main__":
    build_olist_db()