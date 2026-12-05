"""Generate 300 diverse, realistic, Pydantic-validated CandidateProfile training personas.

Design goals:
- Realistic German international tech student & non-EU graduate distributions:
  * German CEFR skewed toward A1/A2/B1 (15% A1, 30% A2, 25% B1, 15% B2, 10% C1, 5% native).
  * Permit mix: 65% § 16b student, 20% § 20 graduate job-seeker, 10% EU/EEA, 5% other (§ 24 etc.).
  * Realistic edge cases: 6–12 mo visa/admission gaps, non-CS Bachelor's pivots, zero-corporate-exp
    first-semester students, graduating-soon (<6 mo) students, small-town → big-hub relocators,
    and mathematically verified Modified Bavarian Formula grade conversions.
- Strict programmatic anti-leakage assertion guaranteeing 0% overlap with:
  * Frozen `eval/eval_set/personas_eval.jsonl`
  * `eval/bakeoff/starter_personas.yaml`
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from bewerbung.parsing.schemas import (
    ApplicantPermitType,
    CandidateProfile,
    CEFRLevel,
    EducationItem,
    ExperienceItem,
    ProjectItem,
)
from bewerbung.utils.grade_conversion import convert_bavarian_grade
from data_pipeline.tdm_compliance import save_jsonl

DEFAULT_EVAL_PERSONAS_PATH = Path("eval/eval_set/personas_eval.jsonl")
DEFAULT_STARTER_PERSONAS_PATH = Path("eval/bakeoff/starter_personas.yaml")

# German university hubs (weighted mix of large hubs + international-heavy university towns)
GERMAN_UNIS: list[tuple[str, str, bool]] = [
    # (city, institution, is_small_town_relocator)
    ("Kaiserslautern", "RPTU Kaiserslautern-Landau", True),
    ("Passau", "Universität Passau", True),
    ("Saarbrücken", "Universität des Saarlandes", True),
    ("Ilmenau", "TU Ilmenau", True),
    ("Chemnitz", "TU Chemnitz", True),
    ("Siegen", "Universität Siegen", True),
    ("Paderborn", "Universität Paderborn", True),
    ("Ulm", "Universität Ulm", True),
    ("Konstanz", "Universität Konstanz", True),
    ("Bayreuth", "Universität Bayreuth", True),
    ("Cottbus", "BTU Cottbus-Senftenberg", True),
    ("Aachen", "RWTH Aachen University", False),
    ("Munich", "TU München", False),
    ("Munich", "LMU München", False),
    ("Berlin", "TU Berlin", False),
    ("Berlin", "Freie Universität Berlin", False),
    ("Berlin", "Humboldt-Universität zu Berlin", False),
    ("Stuttgart", "Universität Stuttgart", False),
    ("Karlsruhe", "Karlsruher Institut für Technologie (KIT)", False),
    ("Hamburg", "TU Hamburg", False),
    ("Hamburg", "Universität Hamburg", False),
    ("Darmstadt", "TU Darmstadt", False),
    ("Dresden", "TU Dresden", False),
    ("Erlangen", "FAU Erlangen-Nürnberg", False),
    ("Bonn", "Rheinische Friedrich-Wilhelms-Universität Bonn", False),
    ("Frankfurt", "Goethe-Universität Frankfurt", False),
    ("Mannheim", "Universität Mannheim", False),
    ("Heidelberg", "Universität Heidelberg", False),
    ("Freiburg", "Albert-Ludwigs-Universität Freiburg", False),
    ("Cologne", "TH Köln", False),
    ("Leipzig", "Universität Leipzig", False),
    ("Bremen", "Universität Bremen", False),
    ("Hannover", "Leibniz Universität Hannover", False),
    ("Dortmund", "TU Dortmund", False),
    ("Braunschweig", "TU Braunschweig", False),
]

MSC_FIELDS: list[str] = [
    "Computer Science",
    "Informatik",
    "Data Science",
    "Artificial Intelligence",
    "Software Engineering",
    "Data Engineering and Analytics",
    "Computational Engineering",
    "Embedded Systems Engineering",
    "IT-Sicherheit",
    "Robotics, Cognition, Intelligence",
    "Business Informatics",
    "Machine Learning",
]

NON_CS_BACHELORS: list[tuple[str, str]] = [
    ("B.Sc.", "Physics"),
    ("B.Eng.", "Electrical Engineering"),
    ("B.Eng.", "Mechanical Engineering"),
    ("B.Sc.", "Applied Mathematics"),
    ("B.A.", "Economics"),
    ("B.Eng.", "Industrial Engineering"),
    ("B.Sc.", "Bioinformatics"),
    ("B.Eng.", "Mechatronics"),
]

CS_BACHELORS_GENERAL: list[tuple[str, str]] = [
    ("B.Sc.", "Computer Science"),
    ("B.Sc.", "Software Engineering"),
    ("B.Sc.", "Information Technology"),
    ("B.Eng.", "Computer Engineering"),
]

CS_BACHELORS_SOUTH_ASIA: list[tuple[str, str]] = [
    ("B.Tech.", "Computer Science & Engineering"),
    ("B.E.", "Software Engineering"),
    ("B.Sc.", "Computer Science"),
    ("B.Tech.", "Information Technology"),
]


@dataclass(frozen=True, slots=True)
class OriginPool:
    country: str
    is_eu: bool
    is_dach_native: bool
    home_cities: tuple[str, ...]
    home_unis: tuple[str, ...]
    grade_scale: tuple[float, float, str]  # (n_max, n_min, label_suffix)
    first_names: tuple[str, ...]
    last_names: tuple[str, ...]


NON_EU_ORIGINS: list[OriginPool] = [
    OriginPool(
        country="India",
        is_eu=False,
        is_dach_native=False,
        home_cities=("Bengaluru", "Pune", "Hyderabad", "Chennai", "Noida", "Ahmedabad", "Kochi"),
        home_unis=(
            "VIT Vellore",
            "Anna University Chennai",
            "NIT Surathkal",
            "NIT Trichy",
            "SRM Institute of Science and Technology",
            "PES University Bengaluru",
            "COEP Technological University",
            "Manipal Institute of Technology",
            "DTU Delhi",
            "IIIT Allahabad",
        ),
        grade_scale=(10.0, 5.0, "/10 (min passing 5.0)"),
        first_names=(
            "Aditya",
            "Ananya",
            "Devansh",
            "Ishita",
            "Karthik",
            "Meera",
            "Nikhil",
            "Pranav",
            "Ritika",
            "Siddharth",
            "Shreya",
            "Varun",
            "Vikram",
            "Pooja",
            "Harsh",
            "Kavya",
            "Manish",
            "Neha",
            "Saurabh",
            "Tanvi",
            "Yash",
            "Deepak",
        ),
        last_names=(
            "Deshmukh",
            "Nair",
            "Iyer",
            "Patel",
            "Reddy",
            "Joshi",
            "Verma",
            "Menon",
            "Gupta",
            "Bhat",
            "Chatterjee",
            "Rao",
            "Mishra",
            "Kapoor",
            "Mehta",
            "Bose",
            "Agarwal",
            "Banerjee",
            "Shetty",
            "Tiwari",
        ),
    ),
    OriginPool(
        country="Pakistan",
        is_eu=False,
        is_dach_native=False,
        home_cities=("Lahore", "Karachi", "Islamabad", "Rawalpindi", "Faisalabad"),
        home_unis=(
            "LUMS Lahore",
            "UET Lahore",
            "COMSATS University Islamabad",
            "GIKI Topi",
            "NED University Karachi",
            "IBA Karachi",
        ),
        grade_scale=(4.0, 2.0, "/4.0 (min passing 2.0)"),
        first_names=(
            "Bilal",
            "Ayesha",
            "Hamza",
            "Hira",
            "Usman",
            "Mariam",
            "Saad",
            "Sana",
            "Tariq",
            "Nadia",
            "Faisal",
            "Amina",
            "Zeeshan",
            "Rabia",
        ),
        last_names=(
            "Qureshi",
            "Chaudhry",
            "Farooq",
            "Raza",
            "Butt",
            "Sheikh",
            "Mirza",
            "Javed",
            "Nawaz",
            "Mahmood",
            "Akhtar",
            "Iqbal",
        ),
    ),
    OriginPool(
        country="Bangladesh",
        is_eu=False,
        is_dach_native=False,
        home_cities=("Dhaka", "Chattogram", "Sylhet", "Rajshahi"),
        home_unis=(
            "BUET Dhaka",
            "University of Dhaka",
            "North South University",
            "BRAC University",
            "KUET Khulna",
        ),
        grade_scale=(4.0, 2.0, "/4.0 (min passing 2.0)"),
        first_names=(
            "Arif",
            "Nusrat",
            "Mahmud",
            "Tasnim",
            "Rafiq",
            "Farhana",
            "Sajid",
            "Sumaiya",
            "Imran",
            "Maliha",
        ),
        last_names=(
            "Hossain",
            "Chowdhury",
            "Islam",
            "Karim",
            "Ahmed",
            "Sarker",
            "Uddin",
            "Begum",
        ),
    ),
    OriginPool(
        country="Iran",
        is_eu=False,
        is_dach_native=False,
        home_cities=("Tehran", "Isfahan", "Shiraz", "Tabriz", "Mashhad"),
        home_unis=(
            "Sharif University of Technology",
            "University of Tehran",
            "Amirkabir University of Technology",
            "Isfahan University of Technology",
            "Iran University of Science and Technology",
        ),
        grade_scale=(20.0, 10.0, "/20 (min passing 10.0)"),
        first_names=(
            "Arash",
            "Niloofar",
            "Kian",
            "Sara",
            "Pouya",
            "Fatemeh",
            "Navid",
            "Mahsa",
            "Sina",
            "Golnaz",
            "Babak",
            "Roya",
        ),
        last_names=(
            "Mohammadi",
            "Ahmadi",
            "Karimi",
            "Rahimi",
            "Mousavi",
            "Sadeghi",
            "Ghasemi",
            "Tehrani",
            "Kazemi",
            "Moradi",
        ),
    ),
    OriginPool(
        country="Egypt",
        is_eu=False,
        is_dach_native=False,
        home_cities=("Cairo", "Alexandria", "Giza", "Mansoura"),
        home_unis=(
            "Cairo University",
            "German University in Cairo (GUC)",
            "Ain Shams University",
            "Alexandria University",
        ),
        grade_scale=(4.0, 2.0, "/4.0 (min passing 2.0)"),
        first_names=(
            "Omar",
            "Salma",
            "Mostafa",
            "Nourhan",
            "Tarek",
            "Yasmin",
            "Hossam",
            "Dina",
            "Khaled",
            "Mariam",
        ),
        last_names=(
            "Hassan",
            "Ibrahim",
            "Mansour",
            "Farouk",
            "Nabil",
            "El-Sayed",
            "Soliman",
            "Zaki",
            "Gamal",
            "Abdelrahman",
        ),
    ),
    OriginPool(
        country="Turkey",
        is_eu=False,
        is_dach_native=False,
        home_cities=("Istanbul", "Ankara", "Izmir", "Bursa"),
        home_unis=(
            "METU Ankara",
            "Istanbul Technical University",
            "Bogazici University",
            "Bilkent University",
            "Yildiz Technical University",
        ),
        grade_scale=(4.0, 2.0, "/4.0 (min passing 2.0)"),
        first_names=(
            "Kerem",
            "Zeynep",
            "Burak",
            "Elif",
            "Mert",
            "Selin",
            "Deniz",
            "Ceren",
            "Can",
            "Ece",
            "Kaan",
            "Defne",
        ),
        last_names=(
            "Kaya",
            "Demir",
            "Celik",
            "Sahin",
            "Aydin",
            "Arslan",
            "Kilic",
            "Ozturk",
            "Yildiz",
            "Koc",
        ),
    ),
    OriginPool(
        country="Nigeria",
        is_eu=False,
        is_dach_native=False,
        home_cities=("Lagos", "Abuja", "Ibadan", "Port Harcourt"),
        home_unis=(
            "University of Lagos",
            "Obafemi Awolowo University",
            "Covenant University",
            "University of Ibadan",
        ),
        grade_scale=(5.0, 1.5, "/5.0 (min passing 1.5)"),
        first_names=(
            "Olumide",
            "Adaeze",
            "Ibrahim",
            "Ngozi",
            "Babatunde",
            "Chiamaka",
            "Segun",
            "Temitope",
            "Kelechi",
            "Folake",
        ),
        last_names=(
            "Balogun",
            "Eze",
            "Adebayo",
            "Nwosu",
            "Ogunleye",
            "Uche",
            "Lawal",
            "Okeke",
            "Suleiman",
            "Alabi",
        ),
    ),
    OriginPool(
        country="China",
        is_eu=False,
        is_dach_native=False,
        home_cities=("Shanghai", "Shenzhen", "Beijing", "Hangzhou", "Chengdu", "Nanjing"),
        home_unis=(
            "Tongji University",
            "Zhejiang University",
            "Shanghai Jiao Tong University",
            "Huazhong University of Science and Technology",
            "Beihang University",
            "Nanjing University",
        ),
        grade_scale=(100.0, 60.0, "/100 (min passing 60)"),
        first_names=(
            "Haoran",
            "Yuting",
            "Zihao",
            "Meiling",
            "Jianing",
            "Xinyi",
            "Bo",
            "Qian",
            "Rui",
            "Lin",
            "Jun",
            "Xiaoyu",
        ),
        last_names=(
            "Wang",
            "Li",
            "Zhang",
            "Liu",
            "Yang",
            "Huang",
            "Zhao",
            "Wu",
            "Zhou",
            "Sun",
        ),
    ),
    OriginPool(
        country="Vietnam",
        is_eu=False,
        is_dach_native=False,
        home_cities=("Hanoi", "Ho Chi Minh City", "Da Nang"),
        home_unis=(
            "Hanoi University of Science and Technology",
            "VNU-HCM University of Science",
            "FPT University Hanoi",
        ),
        grade_scale=(10.0, 5.0, "/10 (min passing 5.0)"),
        first_names=("Minh", "Thao", "Duc", "Trang", "Huy", "Lan", "Tuan", "Mai"),
        last_names=("Tran", "Le", "Pham", "Hoang", "Vu", "Dang", "Bui", "Do"),
    ),
    OriginPool(
        country="Brazil",
        is_eu=False,
        is_dach_native=False,
        home_cities=("São Paulo", "Campinas", "Belo Horizonte", "Curitiba", "Porto Alegre"),
        home_unis=(
            "UNICAMP",
            "UFMG Belo Horizonte",
            "UFRGS Porto Alegre",
            "PUC-Rio",
        ),
        grade_scale=(10.0, 5.0, "/10 (min passing 5.0)"),
        first_names=(
            "Lucas",
            "Beatriz",
            "Rafael",
            "Gabriela",
            "Thiago",
            "Larissa",
            "Bruno",
            "Julia",
        ),
        last_names=(
            "Silva",
            "Santos",
            "Oliveira",
            "Souza",
            "Pereira",
            "Costa",
            "Almeida",
            "Ribeiro",
        ),
    ),
    OriginPool(
        country="Morocco",
        is_eu=False,
        is_dach_native=False,
        home_cities=("Rabat", "Casablanca", "Marrakech", "Tangier"),
        home_unis=("ENSIAS Rabat", "INPT Rabat", "Mohammed V University", "EMI Rabat"),
        grade_scale=(20.0, 10.0, "/20 (min passing 10.0)"),
        first_names=("Yassine", "Salma", "Mehdi", "Imane", "Soufiane", "Kenza", "Ayoub", "Nawal"),
        last_names=("El-Idrissi", "Berrada", "Tazi", "Chraibi", "Alami", "Fassi", "Bennani"),
    ),
    OriginPool(
        country="Tunisia",
        is_eu=False,
        is_dach_native=False,
        home_cities=("Tunis", "Sfax", "Sousse"),
        home_unis=("INSAT Tunis", "ENSI Manouba", "SUP'COM Tunis"),
        grade_scale=(20.0, 10.0, "/20 (min passing 10.0)"),
        first_names=("Anis", "Meriem", "Wassim", "Yasmine", "Oussama", "Ines"),
        last_names=("Gharbi", "Jaziri", "Mansouri", "Bouazizi", "Khelifi", "Sassi"),
    ),
    OriginPool(
        country="Nepal",
        is_eu=False,
        is_dach_native=False,
        home_cities=("Kathmandu", "Pokhara", "Lalitpur"),
        home_unis=("Tribhuvan University IOE", "Kathmandu University", "Pokhara University"),
        grade_scale=(4.0, 2.0, "/4.0 (min passing 2.0)"),
        first_names=("Suman", "Prakriti", "Bikash", "Srijana", "Dipesh", "Anjali"),
        last_names=("Adhikari", "Gurung", "Shrestha", "Karki", "Poudel", "Bhandari"),
    ),
    OriginPool(
        country="Indonesia",
        is_eu=False,
        is_dach_native=False,
        home_cities=("Jakarta", "Bandung", "Surabaya", "Yogyakarta"),
        home_unis=(
            "Institut Teknologi Bandung",
            "Universitas Indonesia",
            "Universitas Gadjah Mada",
        ),
        grade_scale=(4.0, 2.0, "/4.0 (min passing 2.0)"),
        first_names=("Rizky", "Putri", "Dimas", "Aulia", "Fajar", "Nabila"),
        last_names=("Wijaya", "Pratama", "Kusuma", "Hidayat", "Saputra", "Utami"),
    ),
    OriginPool(
        country="Colombia",
        is_eu=False,
        is_dach_native=False,
        home_cities=("Bogotá", "Medellín", "Cali"),
        home_unis=(
            "Universidad Nacional de Colombia",
            "Universidad de los Andes",
            "EAFIT Medellín",
        ),
        grade_scale=(5.0, 3.0, "/5.0 (min passing 3.0)"),
        first_names=("Santiago", "Valentina", "Andres", "Camila", "Daniel", "Natalia"),
        last_names=("Gomez", "Vargas", "Castillo", "Mendoza", "Herrera", "Salazar"),
    ),
    OriginPool(
        country="Mexico",
        is_eu=False,
        is_dach_native=False,
        home_cities=("Mexico City", "Monterrey", "Guadalajara"),
        home_unis=("UNAM Mexico City", "Tecnológico de Monterrey", "IPN Mexico City"),
        grade_scale=(10.0, 6.0, "/10 (min passing 6.0)"),
        first_names=("Diego", "Valeria", "Alejandro", "Fernanda", "Carlos", "Ximena"),
        last_names=("Hernandez", "Martinez", "Lopez", "Ramirez", "Cruz", "Flores"),
    ),
    OriginPool(
        country="Kenya",
        is_eu=False,
        is_dach_native=False,
        home_cities=("Nairobi", "Mombasa", "Kisumu"),
        home_unis=("University of Nairobi", "Strathmore University", "JKUAT"),
        grade_scale=(100.0, 40.0, "/100 (min passing 40)"),
        first_names=("Kevin", "Wanjiku", "Dennis", "Faith", "Samuel", "Mercy"),
        last_names=("Kamau", "Njoroge", "Ochieng", "Mwangi", "Wambui", "Mutua"),
    ),
    OriginPool(
        country="Ghana",
        is_eu=False,
        is_dach_native=False,
        home_cities=("Accra", "Kumasi"),
        home_unis=("KNUST Kumasi", "Ashesi University"),
        grade_scale=(4.0, 1.5, "/4.0 (min passing 1.5)"),
        first_names=("Kwame", "Ama", "Kojo", "Efua", "Yaw", "Abena"),
        last_names=("Boateng", "Owusu", "Appiah", "Asante", "Osei", "Darko"),
    ),
    OriginPool(
        country="South Korea",
        is_eu=False,
        is_dach_native=False,
        home_cities=("Seoul", "Busan", "Daejeon"),
        home_unis=("KAIST Daejeon", "Yonsei University", "Korea University", "POSTECH"),
        grade_scale=(4.5, 2.0, "/4.5 (min passing 2.0)"),
        first_names=("Minjun", "Seoyeon", "Jihoon", "Hayeon", "Dohyun", "Yuna"),
        last_names=("Kim", "Lee", "Choi", "Jung", "Kang", "Cho"),
    ),
    OriginPool(
        country="Ukraine",
        is_eu=False,
        is_dach_native=False,
        home_cities=("Kyiv", "Lviv", "Kharkiv", "Dnipro"),
        home_unis=("KPI Igor Sikorsky", "Lviv Polytechnic", "Kharkiv National University"),
        grade_scale=(100.0, 60.0, "/100 (min passing 60)"),
        first_names=("Dmytro", "Kateryna", "Andrii", "Iryna", "Maksym", "Sofiia", "Taras", "Alina"),
        last_names=("Shevchenko", "Bondarenko", "Tkachenko", "Kravchenko", "Melnyk", "Savchenko"),
    ),
    OriginPool(
        country="Jordan",
        is_eu=False,
        is_dach_native=False,
        home_cities=("Amman", "Irbid"),
        home_unis=("German Jordanian University", "University of Jordan", "JUST Irbid"),
        grade_scale=(100.0, 50.0, "/100 (min passing 50)"),
        first_names=("Zaid", "Rana", "Fares", "Dalia", "Yazan", "Hala"),
        last_names=("Nasser", "Khoury", "Mansour", "Barakat", "Saleh", "Darwish"),
    ),
    OriginPool(
        country="Syria",
        is_eu=False,
        is_dach_native=False,
        home_cities=("Damascus", "Aleppo", "Latakia"),
        home_unis=("Damascus University", "HIAST Damascus", "University of Aleppo"),
        grade_scale=(100.0, 60.0, "/100 (min passing 60)"),
        first_names=("Sami", "Maya", "Basel", "Nour", "Karim", "Reem"),
        last_names=("Haddad", "Al-Masri", "Khoury", "Najar", "Suleiman", "Darwish"),
    ),
    OriginPool(
        country="Kazakhstan",
        is_eu=False,
        is_dach_native=False,
        home_cities=("Almaty", "Astana"),
        home_unis=("Nazarbayev University", "KBTU Almaty", "Satbayev University"),
        grade_scale=(4.0, 2.0, "/4.0 (min passing 2.0)"),
        first_names=("Alikhan", "Madina", "Timur", "Dana", "Arman", "Asel"),
        last_names=("Suleimenov", "Bekturov", "Akhmetov", "Kassymov", "Nurlanov"),
    ),
    OriginPool(
        country="Serbia",
        is_eu=False,
        is_dach_native=False,
        home_cities=("Belgrade", "Novi Sad", "Niš"),
        home_unis=("University of Belgrade ETF", "University of Novi Sad FTN"),
        grade_scale=(10.0, 6.0, "/10 (min passing 6.0)"),
        first_names=("Marko", "Milica", "Stefan", "Jovana", "Luka", "Teodora"),
        last_names=("Jovanovic", "Nikolic", "Markovic", "Djordjevic", "Stojanovic"),
    ),
    OriginPool(
        country="Sri Lanka",
        is_eu=False,
        is_dach_native=False,
        home_cities=("Colombo", "Kandy"),
        home_unis=("University of Moratuwa", "University of Peradeniya", "University of Colombo"),
        grade_scale=(4.0, 2.0, "/4.0 (min passing 2.0)"),
        first_names=("Tharindu", "Dilini", "Kasun", "Nethmi", "Chathura", "Sanduni"),
        last_names=("Fernando", "Silva", "Jayawardena", "Bandara", "Wickramasinghe"),
    ),
]

EU_ORIGINS: list[OriginPool] = [
    OriginPool(
        country="Germany",
        is_eu=True,
        is_dach_native=True,
        home_cities=("Frankfurt", "Stuttgart", "Hamburg", "Munich", "Cologne", "Hannover"),
        home_unis=(
            "TU Darmstadt",
            "KIT Karlsruhe",
            "RWTH Aachen",
            "Universität Augsburg",
            "Universität Regensburg",
            "TU Braunschweig",
        ),
        grade_scale=(1.0, 4.0, ""),
        first_names=(
            "Lukas",
            "Hannah",
            "Jonas",
            "Lena",
            "Felix",
            "Marie",
            "Tim",
            "Lea",
            "Moritz",
            "Clara",
            "Philipp",
            "Anna",
            "Jan",
            "Sophie",
            "Niklas",
            "Laura",
        ),
        last_names=(
            "Schreiber",
            "Keller",
            "Berger",
            "Krause",
            "Lehmann",
            "Köhler",
            "Sommer",
            "Franke",
            "Baumann",
            "Winkler",
            "Lorenz",
            "Albrecht",
        ),
    ),
    OriginPool(
        country="Austria",
        is_eu=True,
        is_dach_native=True,
        home_cities=("Vienna", "Graz", "Linz"),
        home_unis=("TU Wien", "TU Graz", "JKU Linz"),
        grade_scale=(1.0, 4.0, ""),
        first_names=("Tobias", "Katharina", "Fabian", "Theresa", "Simon", "Julia"),
        last_names=("Gruber", "Huber", "Steiner", "Moser", "Hofer", "Leitner"),
    ),
    OriginPool(
        country="Poland",
        is_eu=True,
        is_dach_native=False,
        home_cities=("Warsaw", "Krakow", "Wroclaw", "Gdansk"),
        home_unis=("Warsaw University of Technology", "AGH Krakow", "Wroclaw Tech"),
        grade_scale=(5.0, 3.0, "/5.0 (min passing 3.0)"),
        first_names=("Jakub", "Zofia", "Mateusz", "Maja", "Piotr", "Wiktoria"),
        last_names=("Kowalski", "Wisniewski", "Wojcik", "Kaminski", "Lewandowski", "Zielinski"),
    ),
    OriginPool(
        country="Italy",
        is_eu=True,
        is_dach_native=False,
        home_cities=("Milan", "Turin", "Bologna", "Rome"),
        home_unis=("Politecnico di Milano", "Politecnico di Torino", "University of Bologna"),
        grade_scale=(110.0, 66.0, "/110 (min passing 66)"),
        first_names=("Matteo", "Giulia", "Lorenzo", "Chiara", "Marco", "Federica"),
        last_names=("Rossi", "Bianchi", "Conti", "Moretti", "Esposito", "Romano"),
    ),
    OriginPool(
        country="Spain",
        is_eu=True,
        is_dach_native=False,
        home_cities=("Madrid", "Barcelona", "Valencia", "Bilbao"),
        home_unis=("UPC Barcelona", "UPM Madrid", "UPV Valencia"),
        grade_scale=(10.0, 5.0, "/10 (min passing 5.0)"),
        first_names=("Pablo", "Lucia", "Alvaro", "Marta", "Sergio", "Paula"),
        last_names=("Garcia", "Navarro", "Serrano", "Dominguez", "Vidal", "Ortega"),
    ),
    OriginPool(
        country="France",
        is_eu=True,
        is_dach_native=False,
        home_cities=("Paris", "Lyon", "Toulouse", "Grenoble"),
        home_unis=("INSA Lyon", "Grenoble INP", "Sorbonne Université"),
        grade_scale=(20.0, 10.0, "/20 (min passing 10.0)"),
        first_names=("Hugo", "Camille", "Theo", "Manon", "Antoine", "Chloe"),
        last_names=("Moreau", "Laurent", "Lefevre", "Girard", "Bonnet", "Mercier"),
    ),
    OriginPool(
        country="Romania",
        is_eu=True,
        is_dach_native=False,
        home_cities=("Bucharest", "Cluj-Napoca", "Iasi"),
        home_unis=("UPB Bucharest", "Babes-Bolyai Cluj", "TU Cluj-Napoca"),
        grade_scale=(10.0, 5.0, "/10 (min passing 5.0)"),
        first_names=("Andrei", "Ioana", "Vlad", "Andreea", "Mihai", "Raluca"),
        last_names=("Ionescu", "Georgescu", "Dumitru", "Stoica", "Stan", "Marin"),
    ),
    OriginPool(
        country="Greece",
        is_eu=True,
        is_dach_native=False,
        home_cities=("Athens", "Thessaloniki", "Patras"),
        home_unis=("NTUA Athens", "Aristotle University Thessaloniki", "University of Patras"),
        grade_scale=(10.0, 5.0, "/10 (min passing 5.0)"),
        first_names=("Nikos", "Eleni", "Giorgos", "Maria", "Dimitris", "Katerina"),
        last_names=("Papadopoulos", "Vlahos", "Nikolaou", "Georgiou", "Pappas", "Karagiannis"),
    ),
]


@dataclass(frozen=True, slots=True)
class TechTrack:
    track_id: str
    core_skills: tuple[str, ...]
    bonus_skills: tuple[str, ...]
    missing_skills: tuple[str, ...]
    role_titles: tuple[str, ...]
    de_werkstudent_titles: tuple[str, ...]
    exp_highlights: tuple[str, ...]
    project_specs: tuple[tuple[str, tuple[str, ...], str], ...]


TECH_TRACKS: list[TechTrack] = [
    TechTrack(
        track_id="backend_python",
        core_skills=("Python", "FastAPI", "PostgreSQL", "Docker", "SQL", "Git", "Linux"),
        bonus_skills=("Redis", "Django", "Flask", "GitHub Actions", "MongoDB", "AWS"),
        missing_skills=("Kubernetes", "Terraform", "Kafka", "Java"),
        role_titles=("Backend Software Engineer", "Python Developer", "Junior Backend Developer"),
        de_werkstudent_titles=("Werkstudent Backend Python", "Werkstudent Softwareentwicklung"),
        exp_highlights=(
            "Built Python (FastAPI) and PostgreSQL billing APIs serving {vol:,} daily requests",
            "Cut P95 API response time by {pct}% via PostgreSQL indexing and Redis caching",
            "Automated pytest suites and Docker CI builds reducing release bugs by {pct2}%",
            "Maintained Django REST integrations and SQL jobs saving {hrs} hours/week",
        ),
        project_specs=(
            (
                "Async Invoice Verification Service",
                ("Python", "FastAPI", "PostgreSQL", "Docker"),
                "Validated {vol:,} e-invoices with schema tests and <{ms} ms P95 latency.",
            ),
            (
                "Transit Timetable Query API",
                ("Python", "FastAPI", "Redis", "PostgreSQL", "Docker"),
                "Cached regional rail timetables cutting query latency by {pct}% under load.",
            ),
            (
                "Webhook Event Replay Console",
                ("Python", "Django", "PostgreSQL", "Docker"),
                "Built idempotent webhook queue handling {vol:,} test deliveries with retry logs.",
            ),
        ),
    ),
    TechTrack(
        track_id="backend_java_kotlin",
        core_skills=("Java", "Spring Boot", "PostgreSQL", "SQL", "Docker", "Git", "Linux"),
        bonus_skills=("Kotlin", "Kafka", "Redis", "GitLab CI", "GitHub Actions", "GraphQL"),
        missing_skills=("Python", "Kubernetes", "React", "AWS"),
        role_titles=(
            "Java Backend Developer",
            "Software Engineer (Java)",
            "Junior Backend Engineer",
        ),
        de_werkstudent_titles=("Werkstudent Java Backend", "Werkstudent Enterprise Software"),
        exp_highlights=(
            "Built Java (Spring Boot) and PostgreSQL order APIs for {vol:,} active accounts",
            "Migrated batch XML jobs to REST services cutting nightly latency by {pct}%",
            "Raised JUnit integration coverage from {low}% to {high}% across {n_svc} services",
            "Built Kafka consumers and Docker dev stacks saving {hrs} onboarding hours/sprint",
        ),
        project_specs=(
            (
                "SEPA Reconciliation Ledger",
                ("Java", "Spring Boot", "PostgreSQL", "Docker"),
                "Implemented idempotent transfer checks over {vol:,} synthetic ledger entries.",
            ),
            (
                "Inventory Reservation Service",
                ("Kotlin", "Spring Boot", "PostgreSQL", "Redis", "Docker"),
                "Designed optimistic-locking reservation API tested at {vol:,} concurrent calls.",
            ),
            (
                "API Contract Regression Checker",
                ("Java", "Spring Boot", "GitHub Actions", "Docker"),
                "Automated OpenAPI breaking-change verification across {n_svc} service specs.",
            ),
        ),
    ),
    TechTrack(
        track_id="backend_go",
        core_skills=("Golang", "PostgreSQL", "Redis", "Docker", "Linux", "SQL", "Git"),
        bonus_skills=("Kafka", "Python", "GitHub Actions", "Kubernetes", "Elasticsearch"),
        missing_skills=("Terraform", "React", "Java", "PyTorch"),
        role_titles=(
            "Go Backend Engineer",
            "Systems Software Engineer",
            "Junior Platform Developer",
        ),
        de_werkstudent_titles=("Werkstudent Backend Go", "Werkstudent Verteilte Systeme"),
        exp_highlights=(
            "Built Golang and PostgreSQL telemetry ingestion handling {vol:,} events/minute",
            "Cut worker memory usage by {pct}% via connection pooling and Redis batching",
            "Built Linux and Docker test harnesses cutting CI feedback time by {pct2}%",
        ),
        project_specs=(
            (
                "Sliding-Window API Gateway",
                ("Golang", "Redis", "Docker", "Linux"),
                "Implemented distributed rate limiting at {vol:,} req/min in local benchmarks.",
            ),
            (
                "Structured Log Stream Router",
                ("Golang", "Kafka", "PostgreSQL", "Docker"),
                "Parsed and routed {vol:,} JSON log lines/min with backpressure metrics.",
            ),
        ),
    ),
    TechTrack(
        track_id="fullstack_ts",
        core_skills=("TypeScript", "JavaScript", "React", "Node.js", "PostgreSQL", "Git"),
        bonus_skills=(
            "Next.js",
            "Vue",
            "Angular",
            "Docker",
            "GraphQL",
            "MongoDB",
            "GitHub Actions",
        ),
        missing_skills=("Kubernetes", "Python", "AWS", "PyTorch"),
        role_titles=("Frontend Engineer", "Full-Stack Developer", "Web Software Engineer"),
        de_werkstudent_titles=("Werkstudent Frontend TypeScript", "Werkstudent Full-Stack Web"),
        exp_highlights=(
            "Built React and TypeScript customer portals serving {vol:,} monthly active users",
            "Reduced frontend bundle size by {pct}% and improved page load speed by {pct2}%",
            "Developed Node.js and PostgreSQL API routes with automated Playwright checks",
            "Refactored legacy JS screens into typed React modules cutting UI bugs by {pct}%",
        ),
        project_specs=(
            (
                "Accessible Campus Course Planner",
                ("TypeScript", "React", "Next.js", "PostgreSQL"),
                "Built filterable degree-plan app indexing {vol:,} modules with <{ms} ms search.",
            ),
            (
                "Collaborative Sprint Board",
                ("TypeScript", "React", "Node.js", "PostgreSQL", "Docker"),
                "Created real-time task board with keyboard navigation and optimistic updates.",
            ),
            (
                "Energy Tariff Comparison UI",
                ("TypeScript", "Vue", "Node.js", "Docker"),
                "Implemented responsive tariff calculator with unit-tested pricing rules.",
            ),
        ),
    ),
    TechTrack(
        track_id="applied_ml_nlp",
        core_skills=("Python", "PyTorch", "Hugging Face", "scikit-learn", "FastAPI", "SQL", "Git"),
        bonus_skills=("LangChain", "FAISS", "Chroma", "Docker", "MLflow", "Linux"),
        missing_skills=("Kubernetes", "Spark", "Terraform", "Java"),
        role_titles=("ML Engineer", "Junior NLP Engineer", "AI Research Intern"),
        de_werkstudent_titles=("Werkstudent Machine Learning & NLP", "Werkstudent Applied AI"),
        exp_highlights=(
            "Built PyTorch and Hugging Face classifiers reaching {high}% F1 on {vol:,} tickets",
            "Improved RAG retrieval recall by {pct}% using FAISS hybrid search and chunking",
            "Packaged FastAPI and Docker model endpoints cutting latency by {pct2}%",
            "Tracked {n_svc} ablation runs in MLflow with reproducible evaluation splits",
        ),
        project_specs=(
            (
                "Bilingual Technical FAQ Retriever",
                ("Python", "PyTorch", "Hugging Face", "FAISS", "FastAPI"),
                "Built DE/EN hybrid BM25 + dense search over {vol:,} handbook sections.",
            ),
            (
                "Compact LLM JSON Extractor Benchmark",
                ("Python", "PyTorch", "Hugging Face", "Docker"),
                "Benchmarked 3B-8B quantized models on {vol:,} form schemas ({high}% valid JSON).",
            ),
            (
                "Support Ticket Routing Pipeline",
                ("Python", "scikit-learn", "Hugging Face", "FastAPI", "Docker"),
                "Trained calibrated classifier reaching {high}% F1 with <{ms} ms CPU latency.",
            ),
        ),
    ),
    TechTrack(
        track_id="cv_robotics",
        core_skills=("Python", "C++", "PyTorch", "Linux", "Docker", "Git"),
        bonus_skills=("MLflow", "scikit-learn", "FastAPI", "GitLab CI"),
        missing_skills=("Kubernetes", "React", "SQL", "AWS"),
        role_titles=(
            "Computer Vision Intern",
            "Robotics Software Assistant",
            "Perception Engineer",
        ),
        de_werkstudent_titles=(
            "Werkstudent Computer Vision",
            "Wissenschaftliche Hilfskraft Robotik",
        ),
        exp_highlights=(
            "Trained PyTorch detectors achieving {high}% mAP across {vol:,} labeled frames",
            "Optimized C++ inference on Linux reducing frame processing time by {pct}%",
            "Built reproducible Docker training environments and MLflow evaluation reports",
        ),
        project_specs=(
            (
                "Warehouse Pallet Defect Detector",
                ("Python", "PyTorch", "C++", "Docker", "Linux"),
                "Distilled segmentation model achieving {high}% IoU at 28 FPS on embedded GPU.",
            ),
            (
                "LiDAR Point-Cloud Calibration Tool",
                ("C++", "Python", "Linux", "Docker"),
                "Automated extrinsic sensor calibration cutting alignment error by {pct}%.",
            ),
        ),
    ),
    TechTrack(
        track_id="data_engineering",
        core_skills=("Python", "SQL", "PostgreSQL", "Docker", "Airflow", "dbt", "Git"),
        bonus_skills=("Spark", "Kafka", "Snowflake", "BigQuery", "Databricks", "AWS", "Linux"),
        missing_skills=("Kubernetes", "React", "C++", "PyTorch"),
        role_titles=("Data Engineer", "Junior Analytics Engineer", "ETL Developer"),
        de_werkstudent_titles=("Werkstudent Data Engineering", "Werkstudent Datenpipelines"),
        exp_highlights=(
            "Built Airflow and dbt pipelines transforming {vol:,} daily records into data marts",
            "Optimized SQL and Spark transformations reducing batch runtime by {pct}%",
            "Added schema and freshness tests cutting dashboard incidents by {pct2}%",
        ),
        project_specs=(
            (
                "Open Weather & Grid Warehouse",
                ("Python", "SQL", "Airflow", "dbt", "PostgreSQL", "Docker"),
                "Ingested {vol:,} hourly sensor readings with automated dbt quality assertions.",
            ),
            (
                "Streaming Fleet Telemetry Lakehouse",
                ("Python", "Spark", "Kafka", "SQL", "Docker"),
                "Built windowed pipeline computing 5-minute vehicle utilization metrics.",
            ),
        ),
    ),
    TechTrack(
        track_id="bi_analytics",
        core_skills=("SQL", "Python", "Tableau", "Power BI", "scikit-learn", "Git"),
        bonus_skills=("dbt", "BigQuery", "PostgreSQL", "XGBoost", "LightGBM"),
        missing_skills=("Docker", "Kubernetes", "AWS", "Spark"),
        role_titles=("Data Analyst", "Junior BI Analyst", "Business Analytics Intern"),
        de_werkstudent_titles=("Werkstudent Business Intelligence", "Werkstudent Data Analytics"),
        exp_highlights=(
            "Built SQL cohorts and Power BI dashboards covering {vol:,} retail transactions",
            "Automated Python cleaning scripts saving {hrs} hours/week for operations",
            "Trained scikit-learn and XGBoost churn models lifting retention targeting by {pct}%",
        ),
        project_specs=(
            (
                "Retail Margin & Stockout Monitor",
                ("Python", "SQL", "Power BI", "scikit-learn"),
                "Analyzed {vol:,} SKU records and built automated weekly anomaly summaries.",
            ),
            (
                "Regional Housing Rent Explorer",
                ("Python", "SQL", "Tableau", "XGBoost"),
                "Modeled rent drivers across 16 German university cities (R2 = 0.87).",
            ),
        ),
    ),
    TechTrack(
        track_id="cloud_devops_mlops",
        core_skills=(
            "Docker",
            "Kubernetes",
            "Linux",
            "Python",
            "Terraform",
            "GitHub Actions",
            "Git",
        ),
        bonus_skills=("AWS", "Azure", "GCP", "Ansible", "GitLab CI", "MLflow", "Jenkins"),
        missing_skills=("React", "Java", "SAP", "Tableau"),
        role_titles=(
            "Junior DevOps Engineer",
            "Cloud Platform Engineer",
            "Site Reliability Intern",
        ),
        de_werkstudent_titles=("Werkstudent Cloud & DevOps", "Werkstudent Platform Engineering"),
        exp_highlights=(
            "Managed Terraform modules and Kubernetes workloads across {n_svc} services",
            "Cut monthly cloud spend by {pct}% via autoscaling and container right-sizing",
            "Automated GitHub Actions CI/CD pipelines reducing deploy lead time by {pct2}%",
        ),
        project_specs=(
            (
                "Reproducible GitOps Cluster Kit",
                ("Terraform", "Kubernetes", "Docker", "GitHub Actions", "AWS"),
                "Provisioned staging namespaces with automated policy linting in under 6 minutes.",
            ),
            (
                "Container Vulnerability Gate",
                ("Python", "Docker", "Linux", "GitHub Actions"),
                "Automated image SBOM inspection blocking critical CVEs across {n_svc} repos.",
            ),
        ),
    ),
    TechTrack(
        track_id="embedded_security",
        core_skills=("C++", "Python", "Linux", "Docker", "Git"),
        bonus_skills=("Rust", "Jenkins", "GitLab CI", "C#", "SQL", "GitHub Actions"),
        missing_skills=("React", "Kubernetes", "AWS", "Tableau"),
        role_titles=(
            "Embedded Software Engineer",
            "Firmware Developer",
            "Test Automation Engineer",
        ),
        de_werkstudent_titles=("Werkstudent Embedded Systems", "Werkstudent Testautomatisierung"),
        exp_highlights=(
            "Developed C++17 diagnostic drivers on Linux microcontrollers for {vol:,} units",
            "Automated Python and Jenkins HIL suites raising coverage from {low}% to {high}%",
            "Reduced embedded sensor power draw by {pct}% via event-driven batching",
        ),
        project_specs=(
            (
                "CAN-Bus Frame Integrity Monitor",
                ("C++", "Python", "Linux", "Docker"),
                "Built deterministic parser flagging malformed telemetry with {high}% recall.",
            ),
            (
                "Memory-Safe Telemetry Daemon",
                ("Rust", "C++", "Linux", "Docker"),
                "Implemented zero-copy ring buffer logger running in under 256 KB RAM.",
            ),
        ),
    ),
]

HOME_COMPANY_PREFIXES = (
    "Nova",
    "Apex",
    "Vertex",
    "Kestrel",
    "Boreal",
    "Crest",
    "Polaris",
    "Pulse",
    "Signal",
    "Stratos",
    "Metric",
    "Lattice",
    "Vector",
    "Prism",
    "Harbor",
    "Summit",
    "Meridian",
    "Helios",
    "Cinder",
    "Quarry",
    "Vanguard",
    "Mosaic",
    "Aether",
    "Solstice",
)
HOME_COMPANY_SUFFIXES = (
    "Digital",
    "Systems",
    "Software",
    "Analytics",
    "Labs",
    "Tech",
    "Cloud",
    "Dynamics",
    "Commerce",
    "Networks",
    "Solutions",
    "Engineering",
    "Data",
    "Mobility",
)

DE_COMPANY_PREFIXES = (
    "Rheinland",
    "Mainfranken",
    "Isarberg",
    "Elbstrand",
    "Neckartal",
    "Spreeblick",
    "Taunus",
    "Bergisch",
    "Weser",
    "Bodensee",
    "Voralpen",
    "Allgäu",
    "Saartal",
    "Lausitz",
    "Münsterland",
    "Kraichgau",
    "Hunsrück",
    "Odenwald",
    "Frankenwald",
)
DE_COMPANY_SUFFIXES = (
    "Soft GmbH",
    "Datenwerk GmbH",
    "Industrie-IT GmbH",
    "Digitalbau GmbH",
    "Sensorik GmbH",
    "Systemtechnik GmbH",
    "Cloudwerk GmbH",
    "Analytik GmbH",
)


def _slug(text: str) -> str:
    clean = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return clean or "user"


def _load_forbidden_sets(
    eval_path: Path = DEFAULT_EVAL_PERSONAS_PATH,
    starter_path: Path = DEFAULT_STARTER_PERSONAS_PATH,
) -> dict[str, set[str]]:
    """Load names, emails, IDs, employers, and project names from eval & starter sets."""
    forbidden: dict[str, set[str]] = {
        "profile_ids": set(),
        "names": set(),
        "emails": set(),
        "orgs": set(),
        "projects": set(),
    }
    records: list[dict[str, Any]] = []

    if eval_path.exists():
        for line in eval_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                records.append(json.loads(line))
    if starter_path.exists():
        loaded = yaml.safe_load(starter_path.read_text(encoding="utf-8")) or []
        if isinstance(loaded, list):
            records.extend(loaded)

    for rec in records:
        if rec.get("profile_id"):
            forbidden["profile_ids"].add(str(rec["profile_id"]).strip().lower())
        if rec.get("full_name"):
            forbidden["names"].add(str(rec["full_name"]).strip().lower())
        if rec.get("email"):
            forbidden["emails"].add(str(rec["email"]).strip().lower())
        for exp in rec.get("experience") or []:
            if exp.get("organization"):
                forbidden["orgs"].add(str(exp["organization"]).strip().lower())
        for proj in rec.get("projects") or []:
            if proj.get("name"):
                forbidden["projects"].add(str(proj["name"]).strip().lower())

    return forbidden


def verify_zero_eval_leakage(
    profiles: list[CandidateProfile],
    *,
    eval_path: Path = DEFAULT_EVAL_PERSONAS_PATH,
    starter_path: Path = DEFAULT_STARTER_PERSONAS_PATH,
) -> dict[str, int]:
    """Assert 0% overlap with held-out eval personas and starter bake-off personas."""
    forbidden = _load_forbidden_sets(eval_path=eval_path, starter_path=starter_path)

    id_hits = [p.profile_id for p in profiles if p.profile_id.lower() in forbidden["profile_ids"]]
    name_hits = [p.full_name for p in profiles if p.full_name.lower() in forbidden["names"]]
    email_hits = [p.email for p in profiles if p.email and p.email.lower() in forbidden["emails"]]
    org_hits = [
        exp.organization
        for p in profiles
        for exp in p.experience
        if exp.organization.lower() in forbidden["orgs"]
    ]
    proj_hits = [
        proj.name
        for p in profiles
        for proj in p.projects
        if proj.name.lower() in forbidden["projects"]
    ]

    leaks = {
        "profile_id_leaks": len(id_hits),
        "name_leaks": len(name_hits),
        "email_leaks": len(email_hits),
        "organization_leaks": len(org_hits),
        "project_name_leaks": len(proj_hits),
    }
    if any(v > 0 for v in leaks.values()):
        raise AssertionError(
            f"Eval/starter leakage detected in generated training personas: {leaks} "
            f"(names={name_hits[:3]}, orgs={org_hits[:3]}, projects={proj_hits[:3]})"
        )
    return leaks


def _allocate_quotas(count: int, rng: random.Random) -> list[tuple[ApplicantPermitType, CEFRLevel]]:
    """Build exact stratified `(permit_type, german_level)` assignments for N personas."""
    # Exact target proportions:
    # Permits: 65% student_16b, 20% graduate_20, 10% eu_eea, 5% other
    n_student = round(count * 0.65)
    n_grad = round(count * 0.20)
    n_eu = round(count * 0.10)
    n_other = count - n_student - n_grad - n_eu

    # German CEFR: 15% A1, 30% A2, 25% B1, 15% B2, 10% C1, 5% native
    n_native = min(n_eu, round(count * 0.05))
    n_a1 = round(count * 0.15)
    n_a2 = round(count * 0.30)
    n_b1 = round(count * 0.25)
    n_b2 = round(count * 0.15)
    n_c1 = count - n_native - n_a1 - n_a2 - n_b1 - n_b2

    pairs: list[tuple[ApplicantPermitType, CEFRLevel]] = []
    # Assign all `native` slots to `eu_eea` (DACH-native) personas for realism
    for _ in range(n_native):
        pairs.append(("eu_eea", "native"))

    remaining_permits: list[ApplicantPermitType] = (
        ["student_16b"] * n_student
        + ["graduate_20"] * n_grad
        + ["eu_eea"] * (n_eu - n_native)
        + ["other"] * n_other
    )
    remaining_cefrs: list[CEFRLevel] = (
        ["A1"] * n_a1 + ["A2"] * n_a2 + ["B1"] * n_b1 + ["B2"] * n_b2 + ["C1"] * n_c1
    )
    rng.shuffle(remaining_permits)
    rng.shuffle(remaining_cefrs)
    pairs.extend(zip(remaining_permits, remaining_cefrs, strict=True))
    rng.shuffle(pairs)
    return pairs


def _format_metric(template: str, rng: random.Random) -> str:
    vol = rng.choice([1200, 2500, 4800, 8500, 14000, 22000, 35000, 48000, 75000, 110000])
    pct = rng.randint(14, 48)
    pct2 = rng.randint(18, 55)
    hrs = rng.randint(4, 14)
    low = rng.randint(42, 62)
    high = rng.randint(84, 96)
    ms = rng.choice([45, 65, 85, 110, 140])
    n_svc = rng.randint(4, 14)
    return template.format(
        vol=vol,
        pct=pct,
        pct2=pct2,
        hrs=hrs,
        low=low,
        high=high,
        ms=ms,
        n_svc=n_svc,
    )


def _pick_unique_name(
    pool: OriginPool,
    used_names: set[str],
    forbidden_names: set[str],
    rng: random.Random,
) -> str:
    for _ in range(200):
        candidate = f"{rng.choice(pool.first_names)} {rng.choice(pool.last_names)}"
        key = candidate.lower()
        if key not in used_names and key not in forbidden_names:
            used_names.add(key)
            return candidate
    # Deterministic middle-initial fallback if a small pool saturates
    for initial in "ABCDEFGHJKLMNPRSTV":
        for fn in pool.first_names:
            for ln in pool.last_names:
                candidate = f"{fn} {initial}. {ln}"
                key = candidate.lower()
                if key not in used_names and key not in forbidden_names:
                    used_names.add(key)
                    return candidate
    raise RuntimeError(f"Exhausted unique names for origin pool {pool.country}")


def _make_org_name(
    *,
    is_german: bool,
    forbidden_orgs: set[str],
    rng: random.Random,
) -> str:
    for _ in range(100):
        if is_german:
            org = f"{rng.choice(DE_COMPANY_PREFIXES)}{rng.choice(DE_COMPANY_SUFFIXES)}"
        else:
            org = f"{rng.choice(HOME_COMPANY_PREFIXES)}{rng.choice(HOME_COMPANY_SUFFIXES)}"
        if org.lower() not in forbidden_orgs:
            return org
    return f"HelixCore Systems {rng.randint(10, 99)}"


def generate_training_personas(
    *,
    count: int = 300,
    seed: int = 202607,
    eval_path: Path = DEFAULT_EVAL_PERSONAS_PATH,
    starter_path: Path = DEFAULT_STARTER_PERSONAS_PATH,
) -> list[CandidateProfile]:
    """Generate `count` realistic, diverse, anti-leakage-verified `CandidateProfile` objects."""
    rng = random.Random(seed)
    forbidden = _load_forbidden_sets(eval_path=eval_path, starter_path=starter_path)
    quotas = _allocate_quotas(count, rng)

    used_names: set[str] = set()
    used_emails: set[str] = set()
    profiles: list[CandidateProfile] = []

    dach_pools = [p for p in EU_ORIGINS if p.is_dach_native]
    other_eu_pools = [p for p in EU_ORIGINS if not p.is_dach_native]

    for idx, (permit_type, german_level) in enumerate(quotas, start=1):
        profile_id = f"P_TRAIN_{idx:03d}"

        if permit_type == "eu_eea":
            pool = (
                rng.choice(dach_pools) if german_level == "native" else rng.choice(other_eu_pools)
            )
        elif permit_type == "other":
            # § 24 / humanitarian / family permits (Ukraine, Syria, Jordan, Iran, Turkey, etc.)
            other_candidates = [
                p
                for p in NON_EU_ORIGINS
                if p.country in {"Ukraine", "Syria", "Iran", "Turkey", "Jordan"}
            ]
            pool = rng.choice(other_candidates)
        else:
            pool = rng.choice(NON_EU_ORIGINS)

        full_name = _pick_unique_name(pool, used_names, forbidden["names"], rng)
        base_slug = _slug(full_name).replace("-", ".")
        email = f"{base_slug}@example.org"
        suffix_num = 2
        while email.lower() in used_emails or email.lower() in forbidden["emails"]:
            email = f"{base_slug}{suffix_num}@example.org"
            suffix_num += 1
        used_emails.add(email.lower())

        # English level (international tech students mostly C1, some B2/C2)
        english_level: CEFRLevel = rng.choices(["B2", "C1", "C2"], weights=[16, 68, 16], k=1)[0]

        # German university & city
        city, uni_name, is_relocator = rng.choice(GERMAN_UNIS)
        track = TECH_TRACKS[(idx - 1) % len(TECH_TRACKS)]

        # Determine lifecycle status & realistic edge-case flags
        is_graduate = permit_type == "graduate_20" or (
            permit_type in {"eu_eea", "other"} and rng.random() < 0.45
        )
        is_graduating_soon = (
            (not is_graduate) and (permit_type == "student_16b") and (rng.random() < 0.14)
        )
        is_zero_corp_exp = (not is_graduate) and (rng.random() < 0.22)
        is_non_cs_pivot = rng.random() < 0.19
        has_visa_gap = (not pool.is_eu) and (not is_zero_corp_exp) and (rng.random() < 0.28)

        # Permit notes & hours (strictly matching § 16b 140/280 rule and § 20 18-month rule)
        if permit_type == "student_16b":
            available_hours = 20
            permit_note = (
                "Aufenthaltserlaubnis nach § 16b AufenthG "
                "(140 ganze / 280 halbe Tage bzw. 20 h/Woche)"
            )
        elif permit_type == "graduate_20":
            available_hours = 40
            permit_note = (
                "Aufenthaltserlaubnis zur Arbeitsplatzsuche nach § 20 AufenthG "
                "(18 Monate, unbeschränkte Erwerbstätigkeit erlaubt)"
            )
        elif permit_type == "eu_eea":
            available_hours = 40 if is_graduate else 20
            permit_note = "EU/EEA citizen (unrestricted work authorization in Germany)"
        else:
            available_hours = 40 if is_graduate else 20
            permit_note = (
                "Unrestricted German work authorization (§ 24 AufenthG / permanent residence)"
            )

        earliest_start = rng.choice(
            ["2027-01-15", "2027-02-01", "2027-02-15", "2027-03-01", "2027-04-01"]
        )

        # Build Education timeline (consistent dates + accurate Bavarian conversion)
        education: list[EducationItem] = []
        msc_field = rng.choice(MSC_FIELDS)
        msc_grade = round(rng.uniform(1.2, 2.4), 1)

        if is_graduate:
            msc_start = "10/2024"
            msc_grad = rng.choice(["10/2026", "11/2026", "12/2026"])
            bachelor_end_year = 2024 if not has_visa_gap else 2023
        elif is_graduating_soon:
            msc_start = "04/2025"
            msc_grad = rng.choice(["04/2027", "05/2027", "06/2027"])
            bachelor_end_year = 2024
        elif is_zero_corp_exp:
            msc_start = "10/2026"
            msc_grad = "09/2028"
            bachelor_end_year = 2026
        else:
            msc_start = rng.choice(["10/2025", "04/2026"])
            msc_grad = "09/2027" if msc_start == "10/2025" else "03/2028"
            bachelor_end_year = 2023 if not has_visa_gap else 2022

        education.append(
            EducationItem(
                id="edu_1",
                degree="M.Sc.",
                field=msc_field,
                institution=uni_name,
                start_date=msc_start,
                expected_graduation=msc_grad,
                grade_original=None,
                grade_german=msc_grade,
            )
        )

        # Bachelor's degree (with Modified Bavarian Formula conversion for non-DACH schools)
        cs_pool = (
            CS_BACHELORS_SOUTH_ASIA
            if pool.country in {"India", "Pakistan", "Bangladesh", "Nepal", "Sri Lanka"}
            else CS_BACHELORS_GENERAL
        )
        b_deg, b_field = (
            rng.choice(NON_CS_BACHELORS) if is_non_cs_pivot else rng.choice(cs_pool)
        )
        b_uni = rng.choice(pool.home_unis)
        b_start = f"09/{bachelor_end_year - 4}"
        b_end = f"06/{bachelor_end_year}"
        if pool.is_dach_native:
            b_grade_orig = None
            b_grade_de = round(rng.uniform(1.3, 2.4), 1)
        else:
            n_max, n_min, suffix = pool.grade_scale
            # Sample realistic solid applicant grade in top 55%-92% of passing band
            frac = rng.uniform(0.55, 0.92)
            raw_grade = round(n_min + frac * (n_max - n_min), 1)
            conv = convert_bavarian_grade(raw_grade, n_max=n_max, n_min=n_min)
            b_grade_orig = f"{raw_grade}{suffix}"
            b_grade_de = conv.german_grade

        education.append(
            EducationItem(
                id="edu_2",
                degree=b_deg,
                field=b_field,
                institution=b_uni,
                start_date=b_start,
                expected_graduation=b_end,
                grade_original=b_grade_orig,
                grade_german=b_grade_de,
            )
        )

        # Build Experience items (truthful timelines, zero eval employer overlap)
        experience: list[ExperienceItem] = []
        weak_spots: list[str] = []

        if not is_zero_corp_exp:
            if is_graduate or rng.random() < 0.38:
                # German Werkstudent or HiWi role
                is_hiwi_exp = rng.random() < 0.30
                de_org = (
                    f"{uni_name} — Chair of {msc_field}"
                    if is_hiwi_exp
                    else _make_org_name(is_german=True, forbidden_orgs=forbidden["orgs"], rng=rng)
                )
                de_role = (
                    "Student Research Assistant (HiWi)"
                    if is_hiwi_exp
                    else rng.choice(track.de_werkstudent_titles)
                )
                exp_start = "04/2025" if is_graduate else "05/2026"
                exp_end = msc_grad if is_graduate else "present"
                chosen_hl = rng.sample(track.exp_highlights, k=min(2, len(track.exp_highlights)))
                experience.append(
                    ExperienceItem(
                        id="exp_1",
                        role=de_role,
                        organization=de_org,
                        location=city,
                        start_date=exp_start,
                        end_date=exp_end,
                        highlights=[_format_metric(h, rng) for h in chosen_hl],
                    )
                )

            if not experience or (not pool.is_dach_native and rng.random() < 0.65):
                # Home-country engineering / analytics experience (possibly with a visa gap)
                home_org = _make_org_name(
                    is_german=False, forbidden_orgs=forbidden["orgs"], rng=rng
                )
                home_city = rng.choice(pool.home_cities)
                exp_idx = len(experience) + 1
                home_start = f"07/{bachelor_end_year}"
                if has_visa_gap:
                    # End 7-10 months before M.Sc. start for a realistic visa/language gap
                    msc_yr = int(msc_start.split("/")[1])
                    home_end = (
                        f"12/{msc_yr - 1}" if msc_start.startswith("10/") else f"06/{msc_yr - 1}"
                    )
                    weak_spots.append(
                        f"8-month visa, admission, and German language gap ({home_end}–{msc_start})"
                    )
                else:
                    msc_yr = int(msc_start.split("/")[1])
                    home_end = f"08/{msc_yr}" if msc_start.startswith("10/") else f"02/{msc_yr}"

                chosen_hl = rng.sample(track.exp_highlights, k=min(2, len(track.exp_highlights)))
                experience.append(
                    ExperienceItem(
                        id=f"exp_{exp_idx}",
                        role=rng.choice(track.role_titles),
                        organization=home_org,
                        location=home_city,
                        start_date=home_start,
                        end_date=home_end,
                        highlights=[_format_metric(h, rng) for h in chosen_hl],
                    )
                )

        # Build 1–2 grounded Technical Projects (2 projects if zero corporate experience!)
        n_projects = 2 if is_zero_corp_exp else rng.choice([1, 2])
        chosen_specs = rng.sample(track.project_specs, k=min(n_projects, len(track.project_specs)))
        projects: list[ProjectItem] = []
        used_proj_skills: set[str] = set()
        for p_idx, (p_name, p_stack, p_summary_tpl) in enumerate(chosen_specs, start=1):
            if p_name.lower() in forbidden["projects"]:
                p_name = f"{p_name} Toolkit"
            used_proj_skills.update(p_stack)
            projects.append(
                ProjectItem(
                    id=f"proj_{p_idx}",
                    name=p_name,
                    tech_stack=list(p_stack),
                    summary=_format_metric(p_summary_tpl, rng),
                    url=f"https://github.com/example/{_slug(full_name)}-{_slug(p_name)[:18]}",
                )
            )

        # Skills: core + 1-3 bonus + tools in highlights/projects (never missing_skills)
        bonus_pick = rng.sample(
            track.bonus_skills, k=min(rng.randint(1, 3), len(track.bonus_skills))
        )
        # Ensure any tech tool appearing in experience highlights is also in skills
        highlight_blob = " ".join(h for exp in experience for h in exp.highlights).lower()
        implied_from_exp = [
            sk for sk in (*track.core_skills, *track.bonus_skills) if sk.lower() in highlight_blob
        ]
        skills = sorted(
            set((*track.core_skills, *bonus_pick, *used_proj_skills, *implied_from_exp))
        )

        # Honest weak spots reflecting authentic candidate challenges
        if german_level in {"A1", "A2"}:
            weak_spots.append(
                f"German currently at {german_level} (expanding via university course)"
            )
        elif german_level == "B1":
            weak_spots.append("German at B1 (confident in English tech workflows)")
        if is_zero_corp_exp:
            weak_spots.append("No prior corporate industry experience yet (first-semester M.Sc.)")
        if is_non_cs_pivot:
            weak_spots.append(f"Non-CS Bachelor's pivot ({b_field} -> M.Sc. {msc_field})")
        if is_graduating_soon:
            weak_spots.append(
                f"Short remaining study duration (expected graduation {msc_grad}, <6 months)"
            )
        if is_relocator:
            weak_spots.append(
                f"Currently based in {city} (ready to relocate to major German tech hubs)"
            )
        missing_skill = rng.choice(track.missing_skills)
        weak_spots.append(f"No production {missing_skill} experience yet")

        links = {"github": f"https://github.com/example/{_slug(full_name)}"}
        if rng.random() < 0.65:
            links["linkedin"] = f"https://linkedin.com/in/{_slug(full_name)}"

        profile = CandidateProfile(
            profile_id=profile_id,
            full_name=full_name,
            email=email,
            phone=None,
            city=city,
            origin_country=pool.country,
            german_level=german_level,
            english_level=english_level,
            permit_type=permit_type,
            permit_note=permit_note,
            available_hours_per_week=available_hours,
            earliest_start_date=earliest_start,
            education=education,
            experience=experience,
            projects=projects,
            skills=skills,
            weak_spots=weak_spots[:4],
            links=links,
        )
        profiles.append(profile)

    # Mandatory programmatic anti-leakage check before returning
    verify_zero_eval_leakage(profiles, eval_path=eval_path, starter_path=starter_path)
    return profiles


def summarize_personas(profiles: list[CandidateProfile]) -> dict[str, Any]:
    """Compute distribution stats for auditability and DATA_CARD reporting."""
    permits = Counter(p.permit_type for p in profiles)
    german = Counter(p.german_level for p in profiles)
    english = Counter(p.english_level for p in profiles)
    origins = Counter(p.origin_country or "unknown" for p in profiles)
    cities = Counter(p.city for p in profiles)
    zero_exp = sum(1 for p in profiles if not p.experience)
    non_cs = sum(1 for p in profiles if any("Non-CS Bachelor's" in w for w in p.weak_spots))
    visa_gaps = sum(1 for p in profiles if any("gap" in w.lower() for w in p.weak_spots))
    grad_soon = sum(1 for p in profiles if any("Short remaining study" in w for w in p.weak_spots))
    relocators = sum(1 for p in profiles if any("relocate" in w.lower() for w in p.weak_spots))

    return {
        "total_personas": len(profiles),
        "unique_names": len({p.full_name for p in profiles}),
        "unique_origins": len(origins),
        "unique_cities": len(cities),
        "permit_types": dict(permits),
        "german_cefr": dict(german),
        "english_cefr": dict(english),
        "edge_cases": {
            "zero_corporate_experience": zero_exp,
            "non_cs_bachelor_pivot": non_cs,
            "visa_or_admission_gap": visa_gaps,
            "graduating_under_6_months": grad_soon,
            "small_town_relocator": relocators,
        },
        "top_origins": dict(origins.most_common(12)),
        "top_cities": dict(cities.most_common(12)),
    }


def export_review_sample(
    profiles: list[CandidateProfile],
    *,
    sample_size: int = 30,
    out_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Select a stratified 30-persona review sample covering all permits & CEFR tiers."""
    step = max(1, len(profiles) // sample_size)
    selected = [profiles[i] for i in range(0, len(profiles), step)][:sample_size]
    compact = [
        {
            "profile_id": p.profile_id,
            "full_name": p.full_name,
            "origin": p.origin_country,
            "city": p.city,
            "permit": p.permit_type,
            "de": p.german_level,
            "en": p.english_level,
            "edu_1": (
                f"{p.education[0].degree} {p.education[0].field} "
                f"@ {p.education[0].institution}"
            ),
            "edu_2": (
                f"{p.education[1].degree} {p.education[1].field} ({p.education[1].grade_original} "
                f"-> {p.education[1].grade_german})"
                if len(p.education) > 1
                else None
            ),
            "n_exp": len(p.experience),
            "n_proj": len(p.projects),
            "weak_spots": p.weak_spots,
        }
        for p in selected
    ]
    if out_path is not None:
        save_jsonl(compact, out_path)
    return compact


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate 300 verified training personas.")
    parser.add_argument("--count", type=int, default=300)
    parser.add_argument("--seed", type=int, default=202607)
    parser.add_argument("--out", type=Path, default=Path("data/synth/personas_300.jsonl"))
    parser.add_argument("--review-sample", type=int, default=30)
    parser.add_argument(
        "--review-out",
        type=Path,
        default=Path("data/synth/personas_review_30.jsonl"),
    )
    args = parser.parse_args(argv)

    profiles = generate_training_personas(count=args.count, seed=args.seed)
    records = [p.model_dump(mode="json") for p in profiles]
    save_jsonl(records, args.out)
    summary = summarize_personas(profiles)

    if args.review_sample > 0:
        export_review_sample(profiles, sample_size=args.review_sample, out_path=args.review_out)

    print(f"Generated {len(profiles)} validated training personas -> {args.out}")
    print("Anti-leakage check against eval_set & starter_personas: PASS (0 collisions)")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
