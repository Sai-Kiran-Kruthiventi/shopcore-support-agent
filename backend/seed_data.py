import random
from datetime import datetime, timedelta, timezone
from backend.database import SessionLocal, init_db, User, Product, Order, hash_password

# 80 Products across 8 e-commerce categories (10 per category)
CATALOG_DATA = [
    # 1. Electronics (PRD-001 to PRD-010)
    ("PRD-001", "NovaPhone 15 Pro 256GB", "Electronics", "NovaTech", 899.00, 4.8, 34, "Flagship 6.3-inch OLED smartphone with triple 48MP camera.", "6.3\" 120Hz OLED | 256GB | 5G | 4500mAh | USB-C"),
    ("PRD-002", "NovaPhone 15 Lite 128GB", "Electronics", "NovaTech", 449.00, 4.4, 52, "Everyday 5G smartphone with all-day battery life.", "6.1\" OLED | 128GB | 5G | 5000mAh | Dual SIM"),
    ("PRD-003", "PixelTab Air 11\" Wi-Fi", "Electronics", "Lumen", 529.00, 4.6, 22, "Slim aluminum tablet for reading, notes, and streaming.", "11\" 2K IPS | 128GB | Stylus Ready | 12hr Battery"),
    ("PRD-004", "AeroCam 4K Action Camera", "Electronics", "AeroGear", 279.00, 4.5, 41, "Waterproof 4K60 action camera with horizon stabilization.", "4K 60fps | Waterproof 10m | Dual Screens | MicroSD"),
    ("PRD-005", "Lumen 55\" 4K QLED Smart TV", "Electronics", "Lumen", 649.00, 4.7, 14, "Borderless 4K QLED TV with Dolby Vision and HDR10+.", "55\" QLED | 4K 120Hz | 4x HDMI 2.1 | Wi-Fi 6"),
    ("PRD-006", "SnapPrint Pocket Photo Printer", "Electronics", "Koda", 89.00, 4.3, 60, "Bluetooth zero-ink instant photo printer for smartphones.", "2x3\" Prints | ZINK Paper | Bluetooth 5.2 | USB-C"),
    ("PRD-007", "CineBeam Portable Mini Projector", "Electronics", "Lumen", 319.00, 4.4, 19, "Compact 1080p LED projector with auto-keystone.", "1080p Native | 600 ANSI Lumens | HDMI + Wi-Fi"),
    ("PRD-008", "VoltCore 20,000mAh Power Bank", "Electronics", "VoltCore", 59.00, 4.7, 85, "65W USB-C PD fast-charging power bank for laptops and phones.", "20,000mAh | 65W PD | 2x USB-C + 1x USB-A | LED Display"),
    ("PRD-009", "VoltCore 100W GaN 4-Port Charger", "Electronics", "VoltCore", 69.00, 4.8, 70, "Compact Gallium Nitride wall charger for 4 devices at once.", "100W Max | 3x USB-C + 1x USB-A | Foldable Plug"),
    ("PRD-010", "DriveGuard 2K Dual Dash Cam", "Electronics", "AeroGear", 119.00, 4.5, 46, "Front and rear night-vision dash camera with GPS logging.", "2K Front + 1080p Rear | GPS | Parking Mode"),

    # 2. Audio & Wearables (PRD-011 to PRD-020)
    ("PRD-011", "SonicPro Studio ANC Headphones", "Audio & Wearables", "SonicPro", 249.00, 4.8, 30, "Over-ear hybrid -42dB ANC headphones with 50hr battery.", "40mm Drivers | LDAC/AAC | 50hr ANC | USB-C DAC"),
    ("PRD-012", "SonicPro Pods Air (USB-C)", "Audio & Wearables", "SonicPro", 129.00, 4.6, 64, "Adaptive ANC wireless earbuds with IPX4 sweat resistance.", "11mm Drivers | 30hr Case | Qi2 Wireless | Hygiene Item"),
    ("PRD-013", "PulseFit Pro GPS Smartwatch", "Audio & Wearables", "PulseFit", 199.00, 4.7, 38, "AMOLED fitness watch with dual-band GPS and ECG sensor.", "1.43\" AMOLED | 5ATM | 14-Day Battery | SpO2"),
    ("PRD-014", "PulseFit Band 8 Activity Tracker", "Audio & Wearables", "PulseFit", 49.00, 4.3, 95, "Lightweight sleep and step tracker with 16-day battery.", "1.6\" AMOLED | Heart Rate | 5ATM | 100+ Workouts"),
    ("PRD-015", "BoomBox Mini Waterproof Speaker", "Audio & Wearables", "SonicPro", 79.00, 4.6, 55, "IP67 dustproof and waterproof portable Bluetooth speaker.", "20W RMS | IP67 | 18hr Playtime | Stereo Pair"),
    ("PRD-016", "SoundBar 3.1 Dolby Atmos", "Audio & Wearables", "Lumen", 299.00, 4.5, 16, "Home theater soundbar with wireless 6.5-inch subwoofer.", "360W Peak | HDMI eARC | Bluetooth 5.3 | Optical"),
    ("PRD-017", "ClearCast USB-C Podcast Mic", "Audio & Wearables", "VoxLab", 99.00, 4.7, 42, "Cardioid condenser microphone with tap-to-mute and gain knob.", "24-bit/96kHz | Cardioid | 3.5mm Zero-Latency Monitor"),
    ("PRD-018", "SonicPro Wired Studio Monitors", "Audio & Wearables", "SonicPro", 149.00, 4.8, 25, "Flat-response closed-back mixing headphones.", "45mm Neodymium | Detachable 3m Cable | 38 Ohm"),
    ("PRD-019", "BoneFlow Open-Ear Running Buds", "Audio & Wearables", "PulseFit", 109.00, 4.4, 33, "Bone-conduction sport headphones for outdoor situational awareness.", "IP68 Waterproof | 10hr Battery | 29g Titanium Frame"),
    ("PRD-020", "VinylSpin Belt-Drive Turntable", "Audio & Wearables", "VoxLab", 189.00, 4.6, 18, "Modern two-speed vinyl record player with built-in preamp.", "33/45 RPM | Bluetooth Out | Carbon Tonearm | RCA"),

    # 3. Computing & Peripherals (PRD-021 to PRD-030)
    ("PRD-021", "ApexBook 14 Ultrabook (16GB/512GB)", "Computing & Peripherals", "ApexPC", 999.00, 4.8, 15, "Featherweight aluminum laptop with 14-inch 2.8K display.", "14\" 2.8K | 16GB RAM | 512GB NVMe | 1.25kg | USB4"),
    ("PRD-022", "KeyCraft K1 Mechanical Keyboard", "Computing & Peripherals", "KeyCraft", 139.00, 4.8, 48, "75% CNC aluminum wireless mechanical keyboard (Tactile Brown).", "75% Layout | Hot-Swap | BT 5.3 + 2.4GHz | 4000mAh"),
    ("PRD-023", "GlidePro Ergonomic Wireless Mouse", "Computing & Peripherals", "KeyCraft", 79.00, 4.7, 62, "Multi-device sculpted productivity mouse with MagScroll wheel.", "8000 DPI | 3 Hosts | Silent Clicks | 70-Day Battery"),
    ("PRD-024", "ViewSharp 27\" 4K USB-C Monitor", "Computing & Peripherals", "Lumen", 379.00, 4.7, 21, "IPS 4K monitor with 90W single-cable USB-C power delivery.", "27\" 4K IPS | 99% sRGB | 90W USB-C | Height Stand"),
    ("PRD-025", "ThunderDock 4 Pro Hub (40Gbps)", "Computing & Peripherals", "ApexPC", 179.00, 4.6, 29, "Thunderbolt 4 dock with 96W charging, 2.5GbE, and dual 4K.", "40Gbps TB4 | 96W PD | 2.5GbE | SD 4.0 | Dual 4K"),
    ("PRD-026", "FlashVault 2TB Portable NVMe SSD", "Computing & Peripherals", "VoltCore", 159.00, 4.9, 54, "Pocket-sized rugged external SSD with 1050MB/s read speeds.", "2TB | USB 3.2 Gen 2 | IP55 Dust/Water | AES-256"),
    ("PRD-027", "StreamEye 4K HDR Webcam", "Computing & Peripherals", "VoxLab", 119.00, 4.5, 40, "Auto-framing 4K webcam with dual noise-reducing mics.", "4K 30fps / 1080p 60fps | Privacy Shutter | USB-C"),
    ("PRD-028", "MeshWave Wi-Fi 6E Router (2-Pack)", "Computing & Peripherals", "ApexPC", 229.00, 4.6, 24, "Whole-home tri-band Wi-Fi 6E mesh system covering 5,000 sq ft.", "AXE5400 | 2.5Gbps WAN | 150+ Devices | App Setup"),
    ("PRD-029", "KeyCraft Aluminum Vertical Stand", "Computing & Peripherals", "KeyCraft", 49.00, 4.7, 73, "Weighted solid aluminum vertical dock for closed-lid laptops.", "Adjustable 12-28mm | Silicone Grip | 680g Base"),
    ("PRD-030", "MagPad Qi2 Vegan Leather Desk Mat", "Computing & Peripherals", "KeyCraft", 64.00, 4.5, 51, "900x400mm desk mat with detachable 15W magnetic Qi2 charger.", "900x400mm | 15W Qi2 | Water-Repellent Microfiber"),

    # 4. Home & Kitchen (PRD-031 to PRD-040)
    ("PRD-031", "CrispAir 6Qt Digital Air Fryer", "Home & Kitchen", "HearthCo", 109.00, 4.7, 45, "Rapid-circulation 6-quart air fryer with 8 one-touch presets.", "6 Quart | 1700W | Dishwasher-Safe Basket | BPA-Free"),
    ("PRD-032", "BaristaOne 15-Bar Espresso Maker", "Home & Kitchen", "HearthCo", 249.00, 4.6, 20, "Compact stainless espresso machine with steam milk frother.", "15-Bar Pump | 1.5L Tank | PID Temp Control | 58mm"),
    ("PRD-033", "PureBreeze HEPA H13 Air Purifier", "Home & Kitchen", "PureHome", 149.00, 4.8, 36, "Whisper-quiet air purifier for rooms up to 500 sq ft.", "True HEPA H13 | Carbon Filter | 22dB Sleep Mode"),
    ("PRD-034", "RoboSweep LiDAR Robot Vacuum", "Home & Kitchen", "PureHome", 349.00, 4.6, 17, "Smart laser-mapping robot vacuum and mop with app scheduling.", "5000Pa Suction | LiDAR Map | 150min Run | Auto-Dock"),
    ("PRD-035", "BrewTemp Gooseneck Electric Kettle", "Home & Kitchen", "HearthCo", 69.00, 4.8, 58, "Variable-temperature pour-over kettle with 60-min hold mode.", "0.9L Stainless | 1200W | 1°F Precision | Auto-Off"),
    ("PRD-036", "ChefForge 8\" Damascus Chef Knife", "Home & Kitchen", "HearthCo", 84.00, 4.9, 44, "67-layer high-carbon stainless steel chef knife with walnut handle.", "8-Inch Blade | 60 HRC | Full Tang | Gift Box"),
    ("PRD-037", "BlendMax 1200W Countertop Blender", "Home & Kitchen", "HearthCo", 94.00, 4.5, 39, "High-torque smoothie and ice-crushing blender with glass jar.", "1200W Motor | 64oz Borosilicate Jar | 6 Stainless Blades"),
    ("PRD-038", "SteamGlide Pro Garment Steamer", "Home & Kitchen", "PureHome", 44.00, 4.4, 67, "30-second heat-up handheld travel and home fabric steamer.", "1500W | 260ml Tank | Ceramic Plate | Anti-Drip"),
    ("PRD-039", "ThermoLock Insulated 32oz Flask", "Home & Kitchen", "TrailPeak", 32.00, 4.8, 120, "Double-wall vacuum stainless bottle keeping drinks cold 24 hours.", "32oz | 18/8 Steel | Leakproof Straw Lid | Powder Coat"),
    ("PRD-040", "NordicWeave Weighted Blanket 15lb", "Home & Kitchen", "PureHome", 74.00, 4.7, 31, "Breathable organic cotton glass-bead weighted throw blanket.", "60x80\" | 15 lbs | 100% Cotton | Machine Washable"),

    # 5. Fashion & Apparel (PRD-041 to PRD-050)
    ("PRD-041", "UrbanShell Waterproof Rain Jacket", "Fashion & Apparel", "NorthThread", 119.00, 4.6, 42, "Breathable 3-layer seam-sealed shell jacket for daily commutes.", "20K Waterproof | Pit Zips | Recycled Nylon | S-XXL"),
    ("PRD-042", "MerinoLite Everyday Crewneck Tee", "Fashion & Apparel", "NorthThread", 54.00, 4.7, 78, "Odor-resistant 170gsm ultrafine merino wool t-shirt.", "87% Merino / 13% Nylon | Moisture-Wicking | S-XL"),
    ("PRD-043", "StrideCloud Knit Running Sneakers", "Fashion & Apparel", "TrailPeak", 129.00, 4.6, 50, "Responsive foam cushioned daily trainers with breathable mesh.", "8mm Drop | 245g | Recycled Knit Upper | US 7-13"),
    ("PRD-044", "NomadPack 28L Anti-Theft Backpack", "Fashion & Apparel", "NorthThread", 98.00, 4.8, 63, "Weather-resistant commuter backpack with suspended 16\" laptop sleeve.", "28L | 1680D Ballistic Nylon | Luggage Pass-Through"),
    ("PRD-045", "SlimFold RFID Leather Bifold Wallet", "Fashion & Apparel", "NorthThread", 39.00, 4.7, 90, "Full-grain vegetable-tanned leather minimalist card wallet.", "8 Cards + Cash | RFID Blocking | 11mm Slim Profile"),
    ("PRD-046", "PolarShade Polarized Wayfarer Sunglasses", "Fashion & Apparel", "NorthThread", 49.00, 4.5, 84, "UV400 polarized acetate sunglasses with spring hinges.", "UV400 Polarized | Scratch-Resistant | Hard Case Included"),
    ("PRD-047", "FlexWeave Commuter Chino Pants", "Fashion & Apparel", "NorthThread", 78.00, 4.6, 56, "4-way stretch water-repellent tailored pants with hidden zip pocket.", "Cotton-Spandex Blend | Tapered Fit | Sizes 28-38"),
    ("PRD-048", "CloudFleece Heavyweight Hoodie", "Fashion & Apparel", "NorthThread", 68.00, 4.8, 72, "420gsm combed cotton French terry pullover hoodie.", "100% Organic Cotton | Double-Lined Hood | Pre-Shrunk"),
    ("PRD-049", "Weekender 45L Waxed Canvas Duffel", "Fashion & Apparel", "NorthThread", 114.00, 4.7, 29, "Carry-on compliant travel duffel with separate shoe compartment.", "45L | Waxed Canvas | Brass Zippers | Padded Strap"),
    ("PRD-050", "ThermoSocks Merino Crew (3-Pack)", "Fashion & Apparel", "TrailPeak", 28.00, 4.8, 110, "Cushioned seamless-toe merino hiking and everyday socks.", "65% Merino Wool | Arch Support | 3 Pairs"),

    # 6. Fitness & Sports (PRD-051 to PRD-060)
    ("PRD-051", "IronDial 55lb Adjustable Dumbbell", "Fitness & Sports", "IronCore", 189.00, 4.8, 26, "Single-hand twist-lock adjustable dumbbell replacing 10 weights.", "5 to 55 lbs | Steel Plates | Non-Slip Knurled Grip"),
    ("PRD-052", "ZenGrip 6mm Natural Cork Yoga Mat", "Fitness & Sports", "IronCore", 58.00, 4.7, 65, "Antimicrobial cork surface mat with high-density rubber grip base.", "72x26\" | 6mm Thick | Non-Slip When Wet | Carry Strap"),
    ("PRD-053", "DeepPulse Percussion Massage Gun", "Fitness & Sports", "PulseFit", 119.00, 4.6, 48, "Brushless quiet deep-tissue recovery massager with 6 heads.", "5 Speeds | 12mm Amplitude | 4hr Battery | Travel Case"),
    ("PRD-054", "PowerLoop Resistance Band Set (5x)", "Fitness & Sports", "IronCore", 29.00, 4.7, 130, "Heavy-duty fabric and latex pull-up and mobility bands.", "10 to 125 lbs | 5 Resistance Levels | Mesh Bag"),
    ("PRD-055", "SmartScale Wi-Fi Body Composition", "Fitness & Sports", "PulseFit", 49.00, 4.5, 59, "Tempered glass smart scale tracking weight, BMI, and muscle mass.", "14 Metrics | Wi-Fi + BT Sync | Auto-User Recognition"),
    ("PRD-056", "AeroJump Weighted Speed Jump Rope", "Fitness & Sports", "IronCore", 24.00, 4.6, 88, "Dual ball-bearing aluminum handles with adjustable coated steel cable.", "3m Adjustable | 2 Removable Handle Weights | Carry Pouch"),
    ("PRD-057", "TrailPeak 2-Person Ultralight Tent", "Fitness & Sports", "TrailPeak", 179.00, 4.7, 19, "3-season freestanding backpacking tent weighing only 1.8kg.", "20D Ripstop Nylon | 3000mm Waterproof | Aluminum Poles"),
    ("PRD-058", "HydroVest 5L Trail Running Pack", "Fitness & Sports", "TrailPeak", 69.00, 4.6, 37, "Bounce-free hydration vest with two 500ml soft flasks included.", "5L Storage | 2x 500ml Flasks | Reflective Trim"),
    ("PRD-059", "CoreRoller High-Density Foam Roller", "Fitness & Sports", "IronCore", 26.00, 4.7, 92, "18-inch textured EVA muscle recovery roller for back and legs.", "18x5.5\" | Hollow ABS Core | Supports 500 lbs"),
    ("PRD-060", "GripMax Pull-Up Bar (Doorway)", "Fitness & Sports", "IronCore", 38.00, 4.5, 61, "No-screw ergonomic doorway pull-up bar with multi-grip foam.", "Fits 24-36\" Doors | 350 lb Capacity | Silicone Guards"),

    # 7. Books & Stationery (PRD-061 to PRD-070)
    ("PRD-061", "Designing AI Systems (2nd Ed. Hardcover)", "Books & Stationery", "O'Press", 48.00, 4.9, 75, "Practical engineering guide to production LLM, RAG, and agent stacks.", "520 Pages | Hardcover | Full-Color Diagrams | ISBN-978"),
    ("PRD-062", "Deep Python Architecture (Paperback)", "Books & Stationery", "O'Press", 39.00, 4.8, 82, "First-principles guide to async Python, APIs, and clean design.", "410 Pages | Paperback | Code Exercises Included"),
    ("PRD-063", "DotGrid A5 120gsm Hardcover Notebook", "Books & Stationery", "InkCraft", 19.00, 4.8, 150, "Lay-flat stitched notebook with thick bleed-proof dotted pages.", "192 Pages | 120gsm Ivory Paper | 2 Ribbon Markers"),
    ("PRD-064", "Machined Brass Rollerball Pen", "Books & Stationery", "InkCraft", 42.00, 4.7, 68, "Solid CNC brass pen that develops a natural patina over time.", "0.5mm Gel Refill | Schmidt P8126 Compatible | 48g"),
    ("PRD-065", "FocusTimer Visual Pomodoro Desk Clock", "Books & Stationery", "InkCraft", 29.00, 4.6, 77, "Silent rotary dial countdown timer for distraction-free deep work.", "0-60 Min Dial | Silent Sweep | USB-C Rechargeable"),
    ("PRD-066", "FineLine Archival Sketch Pens (8-Set)", "Books & Stationery", "InkCraft", 16.00, 4.8, 140, "Waterproof pigment liners from 0.05mm to 0.8mm plus brush tip.", "8 Nib Sizes | Fade-Proof Black Ink | Acid-Free"),
    ("PRD-067", "SQL & Database Internals Handbook", "Books & Stationery", "O'Press", 44.00, 4.8, 53, "Comprehensive visual guide to B-Trees, indexing, SQLite, and Postgres.", "460 Pages | Paperback | Production Case Studies"),
    ("PRD-068", "Minimalist Felt Desk Organizer Tray", "Books & Stationery", "InkCraft", 24.00, 4.5, 86, "Molded wool-felt catchall tray for pens, keys, and cables.", "28x18cm | 4 Compartments | Recycled Merino Felt"),
    ("PRD-069", "Bamboo Monitor Riser & Drawer", "Books & Stationery", "InkCraft", 54.00, 4.6, 43, "Ergonomic desktop stand with slide-out stationery drawer.", "54x23cm | Solid Bamboo | Holds up to 25kg"),
    ("PRD-070", "DryErase Glass Desktop Whiteboard", "Books & Stationery", "InkCraft", 34.00, 4.7, 64, "Angled tempered glass note pad that fits between keyboard and monitor.", "40x18cm | Hidden Storage | 2 Markers Included"),

    # 8. Smart Home & Lighting (PRD-071 to PRD-080)
    ("PRD-071", "HaloBar Asymmetric Monitor Light", "Smart Home & Lighting", "Lumen", 59.00, 4.8, 57, "Zero-glare LED screen bar with wireless desktop dimmer puck.", "CRI 95+ | 2700K-6500K | USB-C | Wireless Dial"),
    ("PRD-072", "SenseLock Fingerprint Smart Deadbolt", "Smart Home & Lighting", "SafeNest", 169.00, 4.7, 23, "Keyless biometric deadbolt with Matter-over-Thread and auto-lock.", "0.3s Fingerprint | Keypad + Key | 12-Month AA Battery"),
    ("PRD-073", "SafeView 2K Indoor Pan-Tilt Camera", "Smart Home & Lighting", "SafeNest", 49.00, 4.6, 71, "360-degree home security camera with local microSD storage.", "2K QHD | Privacy Lens Cover | Two-Way Audio | Wi-Fi"),
    ("PRD-074", "GlowStrip 5m Smart RGBIC LED Strip", "Smart Home & Lighting", "Lumen", 39.00, 4.5, 80, "Addressable ambient LED light strip compatible with Matter & Alexa.", "5 Meters | 16M Colors | Music Sync | Cuttable"),
    ("PRD-075", "WattSense Smart Plug Energy Monitor (4x)", "Smart Home & Lighting", "SafeNest", 36.00, 4.7, 94, "Compact Matter-certified smart outlets with real-time wattage tracking.", "15A Max | Energy Graph | Matter / HomeKit / Alexa"),
    ("PRD-076", "ClimaDial Smart Learning Thermostat", "Smart Home & Lighting", "SafeNest", 139.00, 4.6, 27, "Minimalist brushed-metal smart thermostat with room temp sensor.", "Energy Star | Geofencing | Multi-Stage HVAC | App"),
    ("PRD-077", "DawnWake Sunrise Alarm Lamp", "Smart Home & Lighting", "Lumen", 52.00, 4.6, 49, "Gradual 30-minute sunrise simulator bedside lamp with white noise.", "20 Brightness Levels | 8 Nature Sounds | Touch Dimmer"),
    ("PRD-078", "DoorBell Pro 2K Wire-Free Video Bell", "Smart Home & Lighting", "SafeNest", 129.00, 4.7, 32, "Head-to-toe 4:3 HDR video doorbell with package detection.", "2K HDR | 180-Day Battery | Free Local Chime Storage"),
    ("PRD-079", "AquaAlert Smart Water Leak Sensor (3x)", "Smart Home & Lighting", "SafeNest", 44.00, 4.8, 66, "Instant phone alert and 100dB siren under-sink leak detectors.", "IP67 | 3-Year Battery | Push + Email Alerts"),
    ("PRD-080", "LumenDesk Architect LED Task Lamp", "Smart Home & Lighting", "Lumen", 79.00, 4.7, 38, "Clamp-mount articulated aluminum desk lamp with stepless dimming.", "CRI 97 | 1200 Lumens | 3-Axis Arm | Memory Function"),
]

# 20 Realistic Customer Accounts (Mix of Prime and Standard)
SAMPLE_USERS = [
    ("catherine.nelson@example.com", "Catherine Nelson", "Prime"),
    ("andrew.gibbs@example.com", "Andrew Gibbs", "Prime"),
    ("dennis.steele@example.com", "Dennis Steele", "Standard"),
    ("priya.sharma@example.com", "Priya Sharma", "Prime"),
    ("alex.rivera@example.com", "Alex Rivera", "Standard"),
    ("rohan.verma@example.com", "Rohan Verma", "Prime"),
    ("maya.patel@example.com", "Maya Patel", "Standard"),
    ("liam.oconnor@example.com", "Liam O'Connor", "Prime"),
    ("sofia.martinez@example.com", "Sofia Martinez", "Standard"),
    ("ethan.brooks@example.com", "Ethan Brooks", "Prime"),
    ("ananya.reddy@example.com", "Ananya Reddy", "Prime"),
    ("noah.kim@example.com", "Noah Kim", "Standard"),
    ("chloe.bennett@example.com", "Chloe Bennett", "Prime"),
    ("vikram.nair@example.com", "Vikram Nair", "Standard"),
    ("hannah.wright@example.com", "Hannah Wright", "Prime"),
    ("daniel.okafor@example.com", "Daniel Okafor", "Standard"),
    ("meera.iyer@example.com", "Meera Iyer", "Prime"),
    ("lucas.morales@example.com", "Lucas Morales", "Standard"),
    ("olivia.chen@example.com", "Olivia Chen", "Prime"),
    ("arjun.menon@example.com", "Arjun Menon", "Standard"),
]


def seed():
    init_db()
    db = SessionLocal()
    rng = random.Random(42)  # Fixed seed so generated orders are clean & reproducible
    now = datetime.now(timezone.utc)

    try:
        if db.query(Product).count() == 0:
            db.add_all([
                Product(
                    product_id=row[0], name=row[1], category=row[2], brand=row[3],
                    price=row[4], rating=row[5], stock=row[6], description=row[7], specs=row[8],
                )
                for row in CATALOG_DATA
            ])
            db.commit()
            print(f"Seeded {len(CATALOG_DATA)} products.")
        else:
            print("Products already seeded, skipping.")

        if db.query(User).count() == 0:
            default_pw = hash_password("pass1234")
            db.add_all([
                User(
                    email=email,
                    name=name,
                    password_hash=default_pw,
                    tier=tier,
                    created_at=now - timedelta(days=rng.randint(95, 365)),
                )
                for email, name, tier in SAMPLE_USERS
            ])
            db.commit()
            print(f"Seeded {len(SAMPLE_USERS)} users (default password: pass1234).")
        else:
            print("Users already seeded, skipping.")

        if db.query(Order).count() == 0:
            orders_to_insert = []
            for email, _, _ in SAMPLE_USERS:
                # Assign 3 to 9 random orders per user (like Amazon 'My Orders')
                num_orders = rng.randint(3, 9)
                for _ in range(num_orders):
                    prod = rng.choice(CATALOG_DATA)
                    pid, price = prod[0], prod[4]
                    qty = rng.choices([1, 2, 3], weights=[75, 20, 5])[0]
                    days_ago = rng.randint(0, 90)

                    # Realistic status based on how recent the order is
                    if days_ago <= 2:
                        status = rng.choices(["Processing", "Shipped"], weights=[75, 25])[0]
                    elif days_ago <= 7:
                        status = rng.choices(["Shipped", "Delivered", "Cancelled"], weights=[60, 30, 10])[0]
                    else:
                        status = rng.choices(["Delivered", "Cancelled"], weights=[88, 12])[0]

                    orders_to_insert.append(
                        Order(
                            user_email=email,
                            product_id=pid,
                            quantity=qty,
                            total_amount=round(price * qty, 2),
                            status=status,
                            created_at=now - timedelta(days=days_ago, hours=rng.randint(0, 23)),
                        )
                    )

            db.add_all(orders_to_insert)
            db.commit()
            print(f"Seeded {len(orders_to_insert)} random orders across {len(SAMPLE_USERS)} users.")
        else:
            print("Orders already seeded, skipping.")
    finally:
        db.close()


if __name__ == "__main__":
    seed()