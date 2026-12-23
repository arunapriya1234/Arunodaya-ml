ASAMYUKTA_HASTAS = (
    ("Patāka", "Flag", "Pathaka"),
    ("Tripatāka", "Three parts of a flag", "Tripataka"),
    ("Ardha-patāka", "Half flag", "Ardhapathaka"),
    ("Kartarīmukha", "Scissors face / parted scissors", "Katrimukha"),
    ("Mayūra", "Peacock", "Mayura"),
    ("Ardhacandra", "Half-moon", "Ardhachandran"),
    ("Arāla", "Bent / arched", "Aralam"),
    ("Śukatunda", "Parrot's beak", "Shukatundam"),
    ("Muṣṭi", "Fist", "Mushti"),
    ("Śikhara", "Peak / spire", "Sikharam"),
    ("Kapittha", "Wood apple fruit", "Kapith"),
    ("Katakāmukha", "Opening of a bracelet / link", "Katakamukha"),
    ("Sūcī", "Needle", "Suchi"),
    ("Candrakalā", "Digit of the moon", "Chandrakala"),
    ("Padmakośa", "Lotus bud", "Padmakosha"),
    ("Sarpaśīrṣa", "Snake's head", "Sarpasirsha"),
    ("Mṛgaśīrṣa", "Deer's head", "Mrigasirsha"),
    ("Siṃhamukha", "Lion's face", "Simhamukham"),
    ("Kāṅgula", "A kind of fruit / bell", "Kangulam"),
    ("Alapadma", "Fully blossomed lotus", "Alapadmam"),
    ("Catura", "Clever / square", "Chaturam"),
    ("Bhramara", "Bee", "Bramaram"),
    ("Hamsāsya", "Swan's beak", "Hamsasyam"),
    ("Hamsapakṣa", "Swan's wing", "Hamsapaksha"),
    ("Saṃdaṃśa", "Tongs / pinch", "Samdamsa"),
    ("Mukula", "Bud", "Mukulam"),
    ("Tāmracūḍa", "Rooster / cock", "Tamarachudam"),
    ("Triśūla", "Trident", "Trishulam"),
)

SAMYUKTA_HASTAS = (
    ("Anjali", "Salutation or greeting", "Anjali"),
    ("Kapota", "Pigeon or casket", "Kapotham"),
    ("Karkata", "Crab", "Karkatta"),
    ("Swastika", "Crossed hands at the wrists", "Swastikam"),
    ("Dola", "Swinging or relaxed arms", "Dola"),
    ("Pushpaputa", "Holding flowers or a flower basket", "Pushpaputa"),
    ("Utsanga", "Embrace or hugging", "Utsanga"),
    ("Sivalinga", "Symbol of Lord Shiva", "Shivalinga"),
    ("Katakavardhana", "Pair of bracelets or coronation", "Katakavardhana"),
    ("Kartarisvastika", "Crossed scissors or sharp arrows", "Kartariswastika"),
    ("Shakata", "Demon gesture or cart", "Sakata"),
    ("Sankha", "Conch shell", "Shanka"),
    ("Chakra", "Wheel or discus", "Chakra"),
    ("Samputa", "Hiding something or a container", "Samputa"),
    ("Pasa", "Rope, cord, or emotional bond", "Pasha"),
    ("Keelaka", "Bound or linked bond / bolt", "Kilaka"),
    ("Matsya", "Fish", "Matsya"),
    ("Kurma", "Tortoise", "Kurma"),
    ("Varaha", "Wild boar", "Varaha"),
    ("Garuda", "Mythological eagle or bird", "Garuda"),
    ("Nagabandha", "Serpent coil", "Nagabandha"),
    ("Khatva", "Bedstead or cot", "Khatva"),
    ("Bherunda", "Pair of lovebirds", "Berunda"),
    ("Avahittha", "Showing strength, shyness, or holding", "Avahittha"),
)

def get_hasta_groups(recognized_classes=()):
    recognized = {name.casefold() for name in recognized_classes}
    return [
        {
            "key": key,
            "name": name,
            "items": [
                {
                    "name": hasta_name,
                    "meaning": meaning,
                    "recognition_class": recognition_class,
                    "recognized": recognition_class.casefold() in recognized,
                }
                for hasta_name, meaning, recognition_class in items
            ],
        }
        for key, name, items in (
            ("asamyuta", "Asamyukta Hasta", ASAMYUKTA_HASTAS),
            ("samyuta", "Samyukta Hasta", SAMYUKTA_HASTAS),
        )
    ]
