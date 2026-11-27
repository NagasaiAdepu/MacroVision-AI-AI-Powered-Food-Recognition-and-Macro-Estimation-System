# MacroVision AI – Food Recognition & Macronutrient Estimation System

Understand Your Food. Track Your Nutrition.

## Pipeline
Food photo → recognition (Gemini vision API) → segmentation (OpenCV GrabCut inside each detected box)
→ portion estimate (vision model, user-correctable) → nutrition lookup (INDB / USDA / custom)
→ `grams / 100 × value per 100 g` → food diary.

```
client/      React + TypeScript + Tailwind + Recharts
server/      Node.js + Express REST API, MongoDB (Mongoose), JWT auth
ai-service/  Python FastAPI: image validation, vision API call, segmentation, evaluation
```

## Run locally
Needs Node 22.9+, Python 3.10+, and MongoDB (local, Atlas, or `docker compose up -d`).

1. `cp .env.example .env`, then set `GEMINI_API_KEY` and `JWT_SECRET`.
2. AI service (terminal 1):
   ```
   cd ai-service
   python -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   uvicorn main:app --port 8000 --env-file ../.env
   ```
3. API (terminal 2): `cd server && npm install && npm run dev`
4. Web app (terminal 3): `cd client && npm install && npm run dev`, then open http://localhost:5173

Single-server demo: `cd client && npm run build`, then open http://localhost:4000.
The camera button needs `localhost` or HTTPS.

## API
All routes except register/login/google/config need `Authorization: Bearer <token>`.

| Method | Route | Purpose |
|---|---|---|
| POST | /api/auth/register, /login, /google | Accounts |
| GET / PUT | /api/auth/me, /api/auth/goals | Profile and daily goals |
| POST | /api/analyze-food | multipart field `image` |
| GET | /api/food-search?q= | Search foods |
| POST | /api/foods | Add a custom food |
| POST / GET | /api/meals | Save / list (`date`, or `from` and `to`) |
| PUT / DELETE | /api/meals/:id | Edit / delete |
| GET | /api/nutrition/daily?date=, /range?from=&to= | Totals |
| GET | /api/images/:id | Owner-only photo |

## Database collections
`users`, `foods` (food items with nutrition per 100 g embedded), `mealimages`, `detections`
(detected food items), `meals` (meal records), `dailysummaries`.

## Nutrition data
- **INDB (Indian Nutrient Databank)**: 1,014 Indian recipes in `server/data/indb.json`, converted with
  `server/scripts/build_food_data.py` from https://github.com/lindsayjaacks/Indian-Nutrient-Databank-INDB-
  Cite: Vijayakumar A, et al. Development of an Indian Food Composition Database. Curr Dev Nutr. 2024
  (https://pmc.ncbi.nlm.nih.gov/articles/PMC11277795). The repository had no licence file when
  downloaded (November 2026): fine to cite in coursework, ask the authors before publishing or commercial use.
- **USDA FoodData Central**: looked up live for foods INDB lacks, cached in MongoDB.
- **Custom**: values the user types in, visible only to that user.

Known data problems: some INDB values look wrong (boiled egg about 45 kcal/100 g; several fried
dishes such as poori and vada above 700 kcal/100 g). The app warns on these. Check any food you demo.
INDB is recipe based; it is not the raw-ingredient IFCT 2017 table.

## Tests
```
cd ai-service && pytest
cd server && npm test      # needs MongoDB; uses and drops database macrovision_test
```

## Measuring accuracy (for your report)
No accuracy figure is claimed. Photograph meals across the categories (single food, multi-item,
thali, biryani, rice with curry, breakfast, western, dessert, poor light, angles), weigh each food,
record `image,food,grams` in `labels.csv`, then with the AI service running:
```
python evaluate.py photos/ labels.csv
```
It reports recall, precision and portion mean absolute percentage error. Calorie error also depends
on which nutrition entry is matched, so compare that separately.

## Limitations
- One 2D photo cannot give exact weight or reveal hidden oil and ingredients.
- Confidence is the model's own rating, not a calibrated probability.
- GrabCut outlines are for display; they do not set the weight.
- No custom YOLOv8-seg / EfficientNet model is trained or included. `ai-service/vision.py`
  (`recognise`) is the place to plug one in.
- Household serving sizes marked "approx." are generic.
- Login token is kept in localStorage; use HTTPS and stronger session handling before real deployment.
- Photos are stored on the server disk and sent to Google for recognition. Free-tier API data may be
  used by Google; do not upload anything private. Not medical advice.
