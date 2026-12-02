"""Build sample.db: a tiny copy of the e-commerce tables, so you can try the agent without Kaggle."""

import sqlite3
from pathlib import Path

import pandas as pd

TABLES = {
    "customers": (
        ["customer_id", "customer_unique_id", "customer_zip_code_prefix", "customer_city", "customer_state"],
        [
            ("c1", "u1", 1310, "sao paulo", "SP"),
            ("c2", "u2", 20040, "rio de janeiro", "RJ"),
            ("c3", "u3", 30110, "belo horizonte", "MG"),
            ("c4", "u4", 80010, "curitiba", "PR"),
            ("c5", "u5", 13010, "campinas", "SP"),
            ("c6", "u6", 24020, "niteroi", "RJ"),
        ],
    ),
    "sellers": (
        ["seller_id", "seller_zip_code_prefix", "seller_city", "seller_state"],
        [("s1", 1310, "sao paulo", "SP"), ("s2", 80010, "curitiba", "PR"), ("s3", 20040, "rio de janeiro", "RJ")],
    ),
    "product_category_name_translation": (
        ["product_category_name", "product_category_name_english"],
        [
            ("beleza_saude", "health_beauty"),
            ("informatica_acessorios", "computers_accessories"),
            ("cama_mesa_banho", "bed_bath_table"),
            ("esporte_lazer", "sports_leisure"),
        ],
    ),
    "products": (
        [
            "product_id", "product_category_name", "product_name_lenght", "product_description_lenght",
            "product_photos_qty", "product_weight_g", "product_length_cm", "product_height_cm", "product_width_cm",
        ],
        [
            ("p1", "beleza_saude", 40, 300, 2, 500, 20, 10, 15),
            ("p2", "informatica_acessorios", 55, 800, 4, 1200, 30, 8, 25),
            ("p3", "cama_mesa_banho", 48, 450, 1, 2000, 40, 15, 30),
            ("p4", "esporte_lazer", 35, 600, 3, 900, 25, 12, 20),
            ("p5", "beleza_saude", 42, 250, 1, 300, 15, 8, 10),
        ],
    ),
    "orders": (
        [
            "order_id", "customer_id", "order_status", "order_purchase_timestamp", "order_approved_at",
            "order_delivered_carrier_date", "order_delivered_customer_date", "order_estimated_delivery_date",
        ],
        [
            ("o1", "c1", "delivered", "2017-10-02 10:56:33", "2017-10-02 11:07:15", "2017-10-04 19:55:00", "2017-10-10 21:25:13", "2017-10-18 00:00:00"),
            ("o2", "c2", "delivered", "2017-11-18 19:28:06", "2017-11-18 19:45:59", "2017-11-22 13:39:59", "2017-12-02 00:28:42", "2017-12-15 00:00:00"),
            ("o3", "c3", "delivered", "2018-01-13 08:23:49", "2018-01-13 08:46:12", "2018-01-15 17:53:00", "2018-01-22 13:19:16", "2018-02-05 00:00:00"),
            ("o4", "c4", "delivered", "2018-02-13 21:18:39", "2018-02-13 22:20:29", "2018-02-14 19:46:34", "2018-02-16 18:17:02", "2018-02-26 00:00:00"),
            ("o5", "c5", "shipped", "2018-03-08 16:57:23", "2018-03-08 17:15:00", "2018-03-12 10:00:00", None, "2018-03-28 00:00:00"),
            ("o6", "c1", "delivered", "2018-03-20 09:10:00", "2018-03-20 09:30:00", "2018-03-21 15:00:00", "2018-03-27 12:00:00", "2018-04-09 00:00:00"),
            ("o7", "c6", "canceled", "2018-04-05 14:00:00", None, None, None, "2018-04-25 00:00:00"),
            ("o8", "c2", "delivered", "2018-04-11 11:45:00", "2018-04-11 12:00:00", "2018-04-12 16:00:00", "2018-04-19 10:30:00", "2018-05-02 00:00:00"),
        ],
    ),
    "order_items": (
        ["order_id", "order_item_id", "product_id", "seller_id", "shipping_limit_date", "price", "freight_value"],
        [
            ("o1", 1, "p1", "s1", "2017-10-06 11:07:15", 29.99, 8.72),
            ("o2", 1, "p2", "s2", "2017-11-22 19:45:59", 239.90, 19.93),
            ("o3", 1, "p3", "s3", "2018-01-18 08:46:12", 199.00, 17.87),
            ("o3", 2, "p5", "s1", "2018-01-18 08:46:12", 18.50, 7.39),
            ("o4", 1, "p4", "s2", "2018-02-19 22:20:29", 99.90, 12.79),
            ("o5", 1, "p2", "s2", "2018-03-14 17:15:00", 145.00, 15.10),
            ("o6", 1, "p1", "s1", "2018-03-26 09:30:00", 29.99, 8.72),
            ("o6", 2, "p4", "s3", "2018-03-26 09:30:00", 59.90, 11.85),
            ("o7", 1, "p3", "s3", "2018-04-10 14:00:00", 89.90, 14.10),
            ("o8", 1, "p5", "s1", "2018-04-17 12:00:00", 25.00, 7.39),
        ],
    ),
    "order_payments": (
        ["order_id", "payment_sequential", "payment_type", "payment_installments", "payment_value"],
        [
            ("o1", 1, "credit_card", 1, 38.71),
            ("o2", 1, "credit_card", 3, 259.83),
            ("o3", 1, "boleto", 1, 242.76),
            ("o4", 1, "credit_card", 2, 112.69),
            ("o5", 1, "debit_card", 1, 160.10),
            ("o6", 1, "voucher", 1, 30.00),
            ("o6", 2, "credit_card", 1, 80.46),
            ("o7", 1, "boleto", 1, 104.00),
            ("o8", 1, "credit_card", 1, 32.39),
        ],
    ),
    "order_reviews": (
        [
            "review_id", "order_id", "review_score", "review_comment_title", "review_comment_message",
            "review_creation_date", "review_answer_timestamp",
        ],
        [
            ("r1", "o1", 5, None, "Arrived early.", "2017-10-11 00:00:00", "2017-10-12 03:43:48"),
            ("r2", "o2", 4, None, None, "2017-12-03 00:00:00", "2017-12-05 19:21:58"),
            ("r3", "o3", 5, "Great", "Very good product.", "2018-01-23 00:00:00", "2018-01-24 21:46:59"),
            ("r4", "o4", 3, None, "It took a while.", "2018-02-17 00:00:00", "2018-02-18 13:02:51"),
            ("r5", "o6", 2, None, "One item was missing.", "2018-03-28 00:00:00", "2018-03-29 10:10:10"),
            ("r6", "o8", 5, None, None, "2018-04-20 00:00:00", "2018-04-21 09:00:00"),
        ],
    ),
    "geolocation": (
        ["geolocation_zip_code_prefix", "geolocation_lat", "geolocation_lng", "geolocation_city", "geolocation_state"],
        [
            (1310, -23.5614, -46.6559, "sao paulo", "SP"),
            (20040, -22.9035, -43.1786, "rio de janeiro", "RJ"),
            (30110, -19.9264, -43.9380, "belo horizonte", "MG"),
            (80010, -25.4296, -49.2713, "curitiba", "PR"),
        ],
    ),
}


def build(path: str = "sample.db") -> Path:
    target = Path(path)
    target.unlink(missing_ok=True)
    with sqlite3.connect(target) as connection:
        for table, (columns, rows) in TABLES.items():
            pd.DataFrame(rows, columns=columns).to_sql(table, connection, index=False)
    connection.close()
    return target


if __name__ == "__main__":
    print(f"Built {build()} with {len(TABLES)} tables.")
