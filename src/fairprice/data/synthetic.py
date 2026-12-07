"""Synthetic data in the exact raw Kaggle schema, used only by `--smoke`.

It lets the whole pipeline (parsing, leakage scrub, photo download, features,
models, conformal, figures, report, app) run in a couple of minutes without the
10 GB download. The price formula has known effects (age, mileage, trim,
damage, salvage, lift kits, ...), so the smoke test also checks that the models
can recover a signal. **None of these numbers belong in the report.**
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..config import LOG, P

MAKES = {
    "Toyota": {"Camry": (26000, "Sedan"), "RAV4": (28000, "SUV / Crossover"), "Tacoma": (32000, "Pickup Truck"), "Corolla": (21000, "Sedan")},
    "Ford": {"F-150": (38000, "Pickup Truck"), "Escape": (26000, "SUV / Crossover"), "Mustang": (30000, "Coupe"), "Explorer": (36000, "SUV / Crossover")},
    "Honda": {"Civic": (22000, "Sedan"), "Accord": (26000, "Sedan"), "CR-V": (27000, "SUV / Crossover")},
    "Chevrolet": {"Silverado 1500": (39000, "Pickup Truck"), "Malibu": (24000, "Sedan"), "Equinox": (26000, "SUV / Crossover")},
    "BMW": {"3 Series": (42000, "Sedan"), "X5": (60000, "SUV / Crossover")},
    "Jeep": {"Wrangler": (33000, "SUV / Crossover"), "Grand Cherokee": (38000, "SUV / Crossover")},
    "Nissan": {"Altima": (24000, "Sedan"), "Rogue": (26000, "SUV / Crossover")},
    "Tesla": {"Model 3": (42000, "Sedan")},
}
TRIMS = [("Base", 0.0), ("SE", 0.04), ("XLT", 0.08), ("Limited", 0.15), ("Sport", 0.10), ("Platinum", 0.22)]
COLORS = {"WHITE": (235, 235, 235), "BLACK": (25, 25, 25), "SILVER": (180, 180, 185), "GRAY": (110, 110, 115),
          "RED": (190, 30, 30), "BLUE": (30, 60, 170), "GREEN": (40, 120, 60), "ORANGE": (230, 120, 20)}
OPTIONS = ["Leather Seats", "Sunroof/Moonroof", "Navigation System", "Backup Camera", "Bluetooth",
           "Heated Seats", "Adaptive Cruise Control", "Premium Package", "Technology Package", "Towing Package"]
GOOD = ["One owner, clean CARFAX!", "Garage kept and well maintained.", "Non-smoker vehicle in excellent condition.",
        "Fully loaded with brand new tires.", "Comes with a 3 month warranty."]
BAD = ["Small dents on rear bumper and some scratches.", "Some rust on the rocker panels.",
       "Mechanic special, check engine light is on, sold as-is.", "Hail damage on the hood."]
MOD = ["Has a 3 inch lift kit and aftermarket wheels.", "Cold air intake and aftermarket exhaust, tuned."]
FILL = ["Recent arrival!", "Priced below market!", "Call today to schedule a test drive.",
        "This vehicle has passed our multi-point inspection.", "Financing available for all credit types."]


def _draw_car(path: Path, rgb, damaged: bool, lifted: bool, rng) -> None:
    from PIL import Image, ImageDraw
    w, h = 160, 120
    im = Image.new("RGB", (w, h), tuple(int(v) for v in rng.integers(170, 235, 3)))  # unique background
    d = ImageDraw.Draw(im)
    d.rectangle([0, 88, w, h], fill=(90, 90, 90))
    lift = 14 if lifted else 0
    d.rectangle([20, 50 - lift, 140, 82 - lift], fill=rgb)
    d.polygon([(45, 50 - lift), (60, 30 - lift), (110, 30 - lift), (125, 50 - lift)], fill=rgb)
    r = 13 if lifted else 10
    for cx in (45, 115):
        d.ellipse([cx - r, 82 - lift - r + 6, cx + r, 82 - lift + r + 6], fill=(20, 20, 20))
    if damaged:
        for _ in range(3):
            x, y = rng.integers(30, 120), rng.integers(52 - lift, 76 - lift)
            d.ellipse([x, y, x + 14, y + 8], fill=(70, 50, 40))
    im.save(path, "JPEG", quality=85)


def make_synthetic(cfg: dict) -> Path:
    raw_dir = P(cfg, "raw_dir")
    out = raw_dir / cfg["data"]["csv_name"]
    if out.exists():
        return out
    n = int(cfg["data"]["n_listings"] * 1.15)
    rng = np.random.default_rng(cfg["data"]["seed"])
    img_src = raw_dir / "synthetic_photos"
    img_src.mkdir(parents=True, exist_ok=True)
    # one shared "placeholder" image to test placeholder detection
    from PIL import Image, ImageDraw
    ph = Image.new("RGB", (160, 120), (240, 240, 240))
    ImageDraw.Draw(ph).text((30, 55), "PHOTO COMING SOON", fill=(0, 0, 0))
    ph.save(img_src / "placeholder.jpg", "JPEG")

    rows = []
    pairs = [(mk, md) for mk, mds in MAKES.items() for md in mds]
    for i in range(n):
        mk, md = pairs[rng.integers(len(pairs))]
        msrp, body = MAKES[mk][md]
        year = int(rng.integers(2005, 2021))
        age = 2020.7 - (year - 0.25)
        miles = float(max(50, rng.normal(12500, 3500) * age))
        trim, tprem = TRIMS[rng.integers(len(TRIMS))]
        color = list(COLORS)[rng.integers(len(COLORS))]
        opts = list(rng.choice(OPTIONS, size=rng.integers(0, 6), replace=False))
        accident = rng.random() < 0.18
        frame = accident and rng.random() < 0.25
        salvage = rng.random() < 0.03
        lifted = body == "Pickup Truck" and rng.random() < 0.15
        bad = rng.random() < 0.12
        good = rng.random() < 0.5
        owners = int(rng.integers(1, 5))
        logp = (np.log(msrp) - 0.11 * age - 0.18 * (miles / 100000) + tprem + 0.012 * len(opts)
                - 0.07 * accident - 0.18 * frame - 0.40 * salvage + 0.12 * lifted - 0.15 * bad + 0.03 * good
                - 0.02 * (owners - 1) + (0.03 if color in ("BLACK", "WHITE") else 0.0) + rng.normal(0, 0.10))
        price = float(np.clip(np.exp(logp), 1200, 140000))
        parts = list(rng.choice(FILL, size=2, replace=False))
        if good:
            parts.append(GOOD[rng.integers(len(GOOD))])
        if bad:
            parts.append(BAD[rng.integers(len(BAD))])
        if lifted:
            parts.append(MOD[0])
        if rng.random() < 0.3:  # leakage that the cleaner must remove
            parts.append(f"Internet price ${price:,.0f}!")
        desc = " ".join(parts) if rng.random() > 0.05 else ""
        lid = str(200000000 + i)
        r = rng.random()
        if r < 0.05:
            url = "file://" + str(img_src / "placeholder.jpg")
        elif r < 0.10:
            url = "file://" + str(img_src / f"missing_{lid}.jpg")   # dead link
        else:
            p = img_src / f"{lid}-pic-152x114.jpeg"
            _draw_car(p, COLORS[color], bad or frame, lifted, rng)
            url = "file://" + str(p)
        rows.append({
            "listing_id": lid, "vin": f"SYN{i:014d}", "price": f"{price:.1f}",
            "is_new": "True" if rng.random() < 0.08 else "False",
            "make_name": mk, "model_name": md, "trim_name": f"{trim} FWD", "year": str(year), "mileage": f"{miles:.0f}",
            "body_type": body, "fuel_type": "Electric" if mk == "Tesla" else "Gasoline",
            "transmission": "A", "wheel_system": "4WD" if body == "Pickup Truck" else "FWD",
            "engine_type": "V6" if msrp > 30000 else "I4", "engine_displacement": "3500.0" if msrp > 30000 else "2000.0",
            "horsepower": str(int(150 + msrp / 200 + 40 * tprem)), "torque": "250 lb-ft @ 4,000 RPM",
            "city_fuel_economy": "22.0", "highway_fuel_economy": "30.0", "maximum_seating": "5 seats",
            "fuel_tank_volume": "15.8 gal", "length": "190.1 in", "width": "73.0 in", "height": "57.0 in",
            "wheelbase": "111.2 in", "listing_color": color, "exterior_color": color.title(),
            "salvage": str(salvage), "theft_title": "False", "has_accidents": str(accident),
            "frame_damaged": str(frame), "owner_count": str(owners), "fleet": "False", "isCab": "False",
            "is_cpo": "", "is_oemcpo": "", "is_certified": "",
            "major_options": str(opts), "description": desc, "main_picture_url": url,
            "latitude": f"{rng.uniform(30, 45):.4f}", "longitude": f"{rng.uniform(-120, -75):.4f}",
            "franchise_dealer": str(rng.random() < 0.6), "seller_rating": f"{rng.uniform(3, 5):.1f}",
            "listed_date": f"2020-0{rng.integers(6, 10)}-{rng.integers(10, 28)}",
            "savings_amount": "0", "daysonmarket": str(int(rng.integers(1, 120))),
        })
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    LOG.info("Wrote synthetic smoke-test CSV: %s (%d rows)", out, len(df))
    return out
