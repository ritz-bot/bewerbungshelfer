# Data Pipeline (Week-0 Job Collectors)

## Live Verification Commands (`curl`)

### 1. Bundesagentur für Arbeit (BA) 2-Step API
```bash
# Step 1: Search listings (returns metadata + refnr)
curl -s -H "X-API-Key: jobboerse-jobsuche" \
  "https://rest.arbeitsagentur.de/jobboerse/jobsuche-service/pc/v6/jobs?was=Werkstudent%20Informatik&size=3"

# Step 2: Base64-encode `refnr` and fetch full description
REF_B64=$(printf '%s' "YOUR_REFNR_HERE" | base64)
curl -s -H "X-API-Key: jobboerse-jobsuche" \
  "https://rest.arbeitsagentur.de/jobboerse/jobsuche-service/pc/v4/jobdetails/${REF_B64}"
```

### 2. Arbeitnow Public JSON API
```bash
curl -s "https://www.arbeitnow.com/api/job-board-api?page=1" | head -c 500
```

## Legal & TDM Hygiene (§44b UrhG)
- Both collectors run `check_tdm_optout()` (`robots.txt` + `TDM-Reservation` header check) before fetching.
- Raw postings are written **only** to gitignored `data/raw/` and deleted after derived-field extraction or Week-0 bake-off completion.
- Keep an attribution linkback to [Arbeitnow.com](https://www.arbeitnow.com/) in `README.md` and `DATA_CARD.md`.
