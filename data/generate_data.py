import csv
import random
import os

random.seed(42)

CATEGORIES = {
    "Food & Dining": [
        "McDonald's", "Starbucks", "Subway", "Chipotle", "Domino's Pizza",
        "Papa John's", "Taco Bell", "Panera Bread", "Dunkin Donuts", "Wendy's",
        "Burger King", "Pizza Hut", "Olive Garden", "Chick-fil-A", "Panda Express",
        "Dairy Queen", "Five Guys", "In-N-Out Burger", "KFC", "Arby's",
        "Little Caesars", "Jimmy John's", "Hardee's", "Jack in the Box", "Sonic Drive-In",
        "Whole Foods Market", "Trader Joe's", "Safeway", "Kroger", "Publix"
    ],
    "Transportation": [
        "Shell Gas Station", "Chevron", "BP Gas Station", "ExxonMobil", "Valero",
        "Uber", "Lyft", "Metro Transit", "Amtrak", "Greyhound",
        "Delta Airlines", "United Airlines", "American Airlines", "Southwest Airlines", "JetBlue",
        "Hertz Car Rental", "Enterprise Rent-A-Car", "Avis Car Rental", "Budget Car Rental", "Turo",
        "ParkWhiz", "SpotHero", "EasyPark", "PARKING METER", "EZ Pass"
    ],
    "Shopping": [
        "Walmart", "Target", "Amazon", "Costco", "Best Buy",
        "Home Depot", "Lowe's", "IKEA", "Macy's", "Nordstrom",
        "TJ Maxx", "Ross Stores", "Marshalls", "Kohl's", "JCPenney",
        "Barnes & Noble", "GameStop", "Nike Store", "Adidas Store", "Foot Locker",
        "Apple Store", "Microsoft Store", "Samsung Store", "Dell Technologies", "HP Store"
    ],
    "Entertainment": [
        "Netflix", "Hulu", "Disney+", "HBO Max", "Amazon Prime Video",
        "Spotify", "Apple Music", "YouTube Premium", "Tidal", "Pandora",
        "AMC Theatres", "Regal Cinemas", "Cinemark", "IMAX", "Alamo Drafthouse",
        "Steam", "PlayStation Store", "Xbox Game Pass", "Nintendo eShop", "Epic Games",
        "Ticketmaster", "StubHub", "Live Nation", "AXS", "Vivid Seats"
    ],
    "Utilities": [
        "Con Edison", "National Grid", "Pacific Gas Electric", "Duke Energy", "Southern Company",
        "Comcast Xfinity", "AT&T Internet", "Verizon Fios", "Spectrum", "Cox Communications",
        "AT&T Mobile", "T-Mobile", "Verizon Wireless", "Sprint", "US Cellular",
        "American Water", "Aqua America", "United Water", "Veolia Water", "California Water",
        "Waste Management", "Republic Services", "Waste Connections", "GFL Environmental", "Casella Waste"
    ],
    "Healthcare": [
        "CVS Pharmacy", "Walgreens", "Rite Aid", "Health Mart", "GoodRx",
        "Quest Diagnostics", "LabCorp", "BioReference", "Sonic Healthcare", "Mayo Clinic",
        "Cleveland Clinic", "Kaiser Permanente", "Blue Cross Blue Shield", "Aetna", "Cigna",
        "UnitedHealthcare", "Humana", "Molina Healthcare", "Centene", "WellCare",
        "Planet Fitness", "Gold's Gym", "LA Fitness", "24 Hour Fitness", "Anytime Fitness"
    ],
    "Education": [
        "Coursera", "Udemy", "LinkedIn Learning", "Skillshare", "MasterClass",
        "Khan Academy", "edX", "Pluralsight", "Codecademy", "Treehouse",
        "College Board", "ETS GRE", "GMAC", "LSAC", "Kaplan Test Prep",
        "Barnes & Noble College", "Follett", "Chegg", "Textbooks.com", "Amazon Textbooks",
        "Grammarly", "Duolingo", "Rosetta Stone", "Babbel", "Pimsleur"
    ],
    "Travel": [
        "Booking.com", "Expedia", "Hotels.com", "Airbnb", "VRBO",
        "Marriott Hotels", "Hilton Hotels", "Hyatt Hotels", "IHG Hotels", "Best Western",
        "Ritz Carlton", "Four Seasons", "Westin Hotels", "Sheraton Hotels", "Holiday Inn",
        "Tripadvisor", "Kayak", "Skyscanner", "Priceline", "Orbitz",
        "Cruise Critic", "Royal Caribbean", "Carnival Cruise", "Norwegian Cruise", "Princess Cruises"
    ],
    "Personal Care": [
        "Sephora", "Ulta Beauty", "Bath & Body Works", "The Body Shop", "Lush",
        "CVS Health", "Walgreens Boots", "Rite Aid Pharmacy", "Target Beauty", "Walmart Beauty",
        "Great Clips", "Supercuts", "Sport Clips", "Hair Cuttery", "Cost Cutters",
        "Nail Salon", "European Wax Center", "Massage Envy", "Hand & Stone", "Xponential Fitness",
        "Drybar", "Blow Bar", "Treat", "Ritual", "Aesop"
    ],
    "Other": [
        "Unknown Merchant", "Miscellaneous", "ATM Withdrawal", "Bank Transfer", "Wire Transfer",
        "PayPal", "Venmo", "Zelle", "Cash App", "Western Union",
        "H&R Block", "TurboTax", "LegalZoom", "Rocket Lawyer", "Avvo",
        "State Farm", "Allstate", "Geico", "Progressive", "USAA",
        "Goodwill", "Salvation Army", "Habitat for Humanity", "Red Cross", "United Way"
    ]
}

AMOUNT_RANGES = {
    "Food & Dining": (5, 75),
    "Transportation": (10, 150),
    "Shopping": (10, 300),
    "Entertainment": (8, 60),
    "Utilities": (30, 250),
    "Healthcare": (15, 500),
    "Education": (10, 200),
    "Travel": (50, 500),
    "Personal Care": (5, 100),
    "Other": (5, 200),
}


def generate_transactions(n=500):
    transactions = []
    categories = list(CATEGORIES.keys())
    tx_id = 1

    for i in range(n):
        category = random.choice(categories)
        merchant = random.choice(CATEGORIES[category])
        low, high = AMOUNT_RANGES[category]
        amount = round(random.uniform(low, high), 2)
        transactions.append({
            "transaction_id": f"TX{tx_id:04d}",
            "merchant": merchant,
            "amount": amount,
            "category": category,
        })
        tx_id += 1

    random.shuffle(transactions)
    return transactions


def save_csv(transactions, filepath):
    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["transaction_id", "merchant", "amount", "category"])
        writer.writeheader()
        writer.writerows(transactions)
    print(f"Saved {len(transactions)} transactions to {filepath}")


if __name__ == "__main__":
    data_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    os.makedirs(data_dir, exist_ok=True)

    all_tx = generate_transactions(500)
    save_csv(all_tx, os.path.join(data_dir, "synthetic_transactions.csv"))
