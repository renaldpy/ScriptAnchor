import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.number_normalizer import expand_numbers


examples = [
    # Percentages
    "two percent",
    "one hundred percent",
    "twenty six point two percent",
    "five point five percent",
    "zero point zero one percent",
    "one and a half percent",
    "three quarters of a percent",
    
    # Decimal numbers
    "twenty six point two",
    "zero point five",
    "one point five",
    "three point one four one five nine",
    "ninety nine point nine nine",
    "point five",
    "twelve point zero",
    
    # Large numbers with magnitudes
    "sixty point nine billion",
    "ninety million",
    "two thousand twenty four",
    "one thousand",
    "one hundred thousand",
    "ten million",
    "five hundred billion",
    "two point five trillion",
    "three point seven million",
    "eight hundred thousand",
    
    # Symbol-based percentages
    "2%",
    "100%",
    "5.5%",
    "0.01%",
    "99.99%",
    "1000%",
    "0.5%",
    
    # Currency with symbols
    "$100",
    "$100 quadrillion",
    "$135 billion",
    "$50 million",
    "$2.5 trillion",
    "$99.99",
    "$0.50",
    "$1,000,000",
    
    # Currency codes
    "USD 100",
    "USD 135 billion",
    "USD 50 million",
    "EUR 100",
    "EUR 50 million",
    "GBP 100",
    "JPY 1000",
    
    # ASEAN regional currencies
    "RM 100",
    "RM 50 million",
    "RM 1.5 billion",
    "S$ 100",
    "S$ 50 million",
    "Rp 1000",
    "Rp 5 trillion",
    "THB 100",
    "฿ 100",
    "₫ 1000",
    "₱ 100",
    "NT$ 100",
    
    # European currencies
    "€ 100",
    "€ 50 million",
    "£ 100",
    "£ 5 billion",
    "Fr 100",
    "CHF 100",
    "kr 100",
    "NOK 100",
    "SEK 100",
    "CZK 100",
    "HUF 1000",
    "PLN 100",
    "RON 100",
    
    # Asian currencies
    "¥ 1000",
    "元 100",
    "CNY 100",
    "₩ 1000",
    "KRW 1000",
    "₹ 100",
    "INR 100",
    "₨ 100",
    "PKR 100",
    "BDT 100",
    "Tk. 100",
    "LKR 100",
    "NPR 100",
    
    # Middle Eastern currencies
    "ILS 100",
    "₪ 100",
    "SAR 100",
    "AED 100",
    "QAR 100",
    "KWD 100",
    "JOD 100",
    "EGP 100",
    
    # African currencies
    "ZAR 100",
    "R 100",
    "KES 100",
    "TZS 100",
    "UGX 100",
    "NGN 100",
    "₦ 100",
    "GHS 100",
    "ETB 100",
    
    # Latin American currencies
    "MXN 100",
    "MX$ 100",
    "BRL 100",
    "R$ 100",
    "ARS 100",
    "CLP 100",
    "COP 100",
    "PEN 100",
    "BOB 100",
    
    # Currency + percentage combinations
    "$100 with 5% tax",
    "USD 100 at 10% interest",
    "RM 50 with 6% service charge",
    "€ 100 + 20% VAT",
    "£ 100 discounted by 15%",
    
    # Fractional numbers
    "one half",
    "three quarters",
    "two thirds",
    "five eighths",
    "one and a half",
    "two and a quarter",
    "three and three quarters",
    
    # Complex mixed examples
    "The total cost is $135 billion and €50 million",
    "USD 100 billion in funding",
    "MYR 1.5 million ringgit",
    "S$ 50 million investment",
    "The price increased by 2.5%",
    "GDP grew by 3.2 percent",
    "Inflation is at 1.5%",
    "The budget is RM 10 billion",
    "The deal is worth $2.5 trillion",
    "The company raised USD 500 million",
    "The project cost € 1.2 billion",
    "The fund has ₩ 100 trillion",
    "The investment is ¥ 50 billion",
    "The revenue is ₹ 100 crore",
    "The population is 1.4 billion",
    "The distance is 5.6 million kilometers",
    
    # Edge cases
    "$0",
    "$0.00",
    "$1",
    "$1.00",
    "$1,000",
    "$1,000,000",
    "USD",
    "EUR",
    "RM",
    "%",
    "100",
    "100.0",
    "100.00",
    "100,000.50",
    
    # Ambiguous symbols with context
    "$100 in Australia",
    "$100 in Canada",
    "$100 in Singapore",
    "$100 in Hong Kong",
    "kr 100 in Denmark",
    "kr 100 in Norway",
    "kr 100 in Sweden",
    "Rs. 100 in India",
    "Rs. 100 in Pakistan",
    "Rs. 100 in Sri Lanka",
]

# for example in examples:

    # print("=" * 60)
    # print(example)
    # print(expand_numbers(example.split()))


print(expand_numbers(["million"]).canonical_words)

print(expand_numbers(["million", "billion"]).canonical_words)

print(expand_numbers(["not", "million", "billion"]).canonical_words)

print(expand_numbers(["not", "million"]).canonical_words)