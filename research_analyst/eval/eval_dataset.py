"""Evaluation dataset: fixed questions with known-good expectations.

Each item carries:

- ``question``: the research question to run through the graph.
- ``expected_route``: the route the supervisor should assign.
- ``key_facts``: short phrases that a good answer should contain. Each one
  appears in the opening sentences of the item's on-topic fixture paper.
- ``fixture_papers``: three papers standing in for live arXiv/OpenAlex
  results - one clearly on-topic paper and two near-topic distractors.

Because the fixtures are fixed and the stub LLM is deterministic, a harness
run over this dataset gives exactly the same scores every time.
"""

from __future__ import annotations


def _paper(title: str, abstract: str, year: int = 2023, source: str = "openalex"):
    return {
        "title": title,
        "authors": ["A. Researcher"],
        "year": year,
        "abstract": abstract,
        "source": source,
        "url": "",
    }


DATASET: list[dict] = [
    {
        "question": "What is the recommended amount of sleep for adults?",
        "expected_route": "fact_lookup",
        "key_facts": ["7 to 9 hours", "memory consolidation"],
        "fixture_papers": [
            _paper(
                "Sleep duration recommendations for healthy adults",
                "Adults should sleep 7 to 9 hours per night on a regular "
                "schedule. Regular sleep in this range supports memory "
                "consolidation and next-day alertness. Sleeping far below "
                "this range was linked with poorer attention in the "
                "reviewed cohorts.",
            ),
            _paper(
                "Daytime napping and alertness in shift workers",
                "Short naps of about 20 minutes improved alertness in "
                "night-shift workers in two small studies. Longer naps "
                "were followed by grogginess on waking. The authors "
                "recommend keeping naps brief and early in the shift.",
            ),
            _paper(
                "Sleep patterns in adolescents and school start times",
                "Adolescents in the sample slept less on school nights "
                "than at weekends. Later school start times were followed "
                "by longer sleep and better attendance. The study covered "
                "students aged 13 to 18 only.",
            ),
        ],
    },
    {
        "question": "How does caffeine affect reaction time?",
        "expected_route": "fact_lookup",
        "key_facts": ["200 milligrams", "four hours"],
        "fixture_papers": [
            _paper(
                "Caffeine and reaction time in sleep-deprived adults",
                "Caffeine doses of 200 milligrams improved reaction time "
                "by about 10 percent in sleep-deprived adults. The benefit "
                "appeared within 30 minutes of drinking coffee and lasted "
                "roughly four hours. Higher doses added little beyond "
                "the 200 milligram level.",
            ),
            _paper(
                "Caffeine intake and endurance exercise performance",
                "Caffeine taken before endurance exercise extended time "
                "to exhaustion in recreational cyclists. The effect was "
                "seen at moderate doses taken one hour before exercise. "
                "Reaction speed was not measured in this trial.",
            ),
            _paper(
                "Decaffeinated coffee and perceived alertness",
                "Participants who drank decaffeinated coffee reported "
                "feeling more alert for a short period after drinking. "
                "Objective tests showed no clear change in performance. "
                "The authors suggest expectation plays a role.",
            ),
        ],
    },
    {
        "question": "What is retrieval augmented generation?",
        "expected_route": "fact_lookup",
        "key_facts": ["external document store", "retrieves relevant passages"],
        "fixture_papers": [
            _paper(
                "Retrieval augmented generation for knowledge-intensive tasks",
                "Retrieval augmented generation is a technique that "
                "connects a language model to an external document store "
                "at query time. Instead of relying only on training data, "
                "the model retrieves relevant passages and conditions its "
                "answer on them. This grounding reduces fabricated "
                "statements in the generated text.",
                source="arxiv",
            ),
            _paper(
                "Fine-tuning language models on domain corpora",
                "Fine-tuning adapts a pretrained language model by "
                "training it further on domain text. The approach updates "
                "model weights rather than supplying documents at query "
                "time. It works well when the target style is stable.",
                source="arxiv",
            ),
            _paper(
                "Prompt design patterns for question answering",
                "This survey catalogues prompt patterns used in question "
                "answering systems. Patterns include few-shot examples "
                "and step-by-step reasoning prompts. Retrieval from "
                "external stores is outside the scope of the survey.",
                source="arxiv",
            ),
        ],
    },
    {
        "question": "How much protein do athletes need each day?",
        "expected_route": "fact_lookup",
        "key_facts": ["1.6 to 2.2 grams", "muscle protein synthesis"],
        "fixture_papers": [
            _paper(
                "Protein intake recommendations for training athletes",
                "Endurance and strength athletes benefit from 1.6 to 2.2 "
                "grams of protein per kilogram of body weight per day. "
                "Intakes in this range maximised muscle protein synthesis "
                "in training studies. Spreading intake across meals "
                "helped athletes reach the daily total.",
            ),
            _paper(
                "Carbohydrate loading before marathon events",
                "Carbohydrate loading in the two days before a marathon "
                "increased muscle glycogen stores in trained runners. "
                "The protocol raised intake to about 10 grams per "
                "kilogram per day. Protein intake was held constant.",
            ),
            _paper(
                "Hydration strategies for team sport athletes",
                "Team sport athletes lost between 1 and 2 percent of body "
                "mass as sweat during matches in warm conditions. "
                "Drinking to thirst replaced most losses in the studied "
                "squads. Electrolyte drinks helped in longer matches.",
            ),
        ],
    },
    {
        "question": (
            "How does aerobic exercise compare with resistance training "
            "for lowering blood pressure?"
        ),
        "expected_route": "comparison",
        "key_facts": ["8 mmHg", "4 mmHg"],
        "fixture_papers": [
            _paper(
                "Aerobic versus resistance exercise and blood pressure",
                "Aerobic exercise lowered systolic blood pressure by an "
                "average of 8 mmHg across the included trials. Resistance "
                "training produced a smaller average reduction of about "
                "4 mmHg, with the largest effects in people with "
                "hypertension. Both forms of exercise helped compared "
                "with no exercise.",
            ),
            _paper(
                "Exercise adherence in community fitness programs",
                "Community programs retained about two thirds of "
                "participants after six months. Group sessions and "
                "reminder messages improved attendance. Blood pressure "
                "was not an outcome in this program review.",
            ),
            _paper(
                "Resting heart rate changes after endurance training",
                "Endurance training lowered resting heart rate by about "
                "5 beats per minute in previously inactive adults. The "
                "change appeared after eight weeks of training. Strength "
                "outcomes were not assessed.",
            ),
        ],
    },
    {
        "question": "What is the difference between supervised and unsupervised learning?",
        "expected_route": "comparison",
        "key_facts": ["labelled examples", "unlabelled data"],
        "fixture_papers": [
            _paper(
                "Supervised and unsupervised learning: a primer",
                "Supervised learning trains models on labelled examples, "
                "where each input comes with a known correct output. "
                "Unsupervised learning instead looks for structure in "
                "unlabelled data, such as clusters or low-dimensional "
                "patterns. The two approaches differ mainly in whether "
                "target outputs are provided during training.",
                source="arxiv",
            ),
            _paper(
                "Semi-supervised learning with limited labels",
                "Semi-supervised methods combine a small labelled set "
                "with a larger unlabelled set. They are useful when "
                "labelling is expensive, for example in medical imaging. "
                "Performance depends heavily on the unlabelled data "
                "distribution.",
                source="arxiv",
            ),
            _paper(
                "Reinforcement learning for robot control",
                "Reinforcement learning trains an agent through rewards "
                "and penalties gathered by acting in an environment. "
                "Recent work applies it to robot grasping and "
                "locomotion. Training can require millions of simulated "
                "steps.",
                source="arxiv",
            ),
        ],
    },
    {
        "question": (
            "How do rooftop solar panels compare with small wind turbines "
            "for home energy?"
        ),
        "expected_route": "comparison",
        "key_facts": ["70 percent", "5 metres per second"],
        "fixture_papers": [
            _paper(
                "Rooftop solar versus small wind for residential energy",
                "Rooftop solar panels generated more consistent output "
                "for suburban homes, covering about 70 percent of average "
                "household demand. Small wind turbines performed well "
                "only at exposed rural sites with steady winds above "
                "5 metres per second. Planning rules also limited "
                "turbine use in built-up areas.",
            ),
            _paper(
                "Battery storage sizing for home solar systems",
                "Home batteries of 5 to 10 kilowatt hours covered most "
                "evening demand for the modelled households. Larger "
                "batteries added little extra self-consumption. Costs "
                "were compared over a 15 year horizon.",
            ),
            _paper(
                "Heat pumps for residential heating: field results",
                "Air source heat pumps delivered seasonal efficiencies "
                "between 2.5 and 3.5 in the monitored homes. Performance "
                "dropped during the coldest weeks. Gas boiler hybrids "
                "were used as backup in some homes.",
            ),
        ],
    },
    {
        "question": "What does the research evidence say about meditation and anxiety?",
        "expected_route": "evidence_review",
        "key_facts": ["47 trials", "eight weeks"],
        "fixture_papers": [
            _paper(
                "Mindfulness meditation programs and anxiety: evidence review",
                "Across 47 trials, mindfulness meditation programs showed "
                "moderate evidence of reduced anxiety symptoms. Benefits "
                "were clearest after eight weeks of regular practice, "
                "with sessions of about 30 minutes a day. Effects on "
                "other outcomes were smaller and less consistent.",
            ),
            _paper(
                "Meditation apps and user engagement",
                "Users of meditation apps completed a median of nine "
                "sessions in the first month. Reminder notifications "
                "raised completion rates slightly. The study measured "
                "engagement, not clinical outcomes.",
            ),
            _paper(
                "Breathing exercises for public speaking anxiety",
                "Slow breathing before a talk reduced self-reported "
                "nervousness in a student sample. The exercise took five "
                "minutes and needed no equipment. Effects were measured "
                "immediately after speaking.",
            ),
        ],
    },
    {
        "question": (
            "What do clinical trials show about vitamin D supplements "
            "and respiratory infections?"
        ),
        "expected_route": "evidence_review",
        "key_facts": ["respiratory infections", "25 nanomoles per litre"],
        "fixture_papers": [
            _paper(
                "Vitamin D supplementation and acute respiratory infections",
                "Pooled clinical trials found that daily vitamin D "
                "supplements reduced the risk of acute respiratory "
                "infections modestly. The protective effect was strongest "
                "in participants who started with low vitamin D levels "
                "below 25 nanomoles per litre. Weekly or monthly large "
                "doses showed no clear benefit.",
            ),
            _paper(
                "Vitamin D status and bone density in older adults",
                "Older adults with low vitamin D status had lower bone "
                "density at the hip in this cohort. Supplementation "
                "combined with calcium slowed bone loss slightly. "
                "Fracture outcomes were inconclusive.",
            ),
            _paper(
                "Zinc lozenges and the common cold",
                "Zinc lozenges started within a day of symptoms shortened "
                "the common cold by about one day in the reviewed trials. "
                "Taste side effects were common. Vitamin supplements "
                "were not part of the intervention.",
            ),
        ],
    },
    {
        "question": "What are the findings from studies on intermittent fasting and weight loss?",
        "expected_route": "evidence_review",
        "key_facts": ["0.8 to 13 percent", "calorie restriction"],
        "fixture_papers": [
            _paper(
                "Intermittent fasting and weight loss: findings from trials",
                "Studies of intermittent fasting reported average weight "
                "loss of 0.8 to 13 percent of body weight over periods of "
                "2 to 26 weeks. Most trials found intermittent fasting "
                "was about as effective as continuous calorie restriction "
                "for weight loss. Dropout rates were similar across "
                "approaches.",
            ),
            _paper(
                "Time-restricted eating and blood glucose",
                "Time-restricted eating modestly improved fasting glucose "
                "in adults with prediabetes in two small trials. Eating "
                "windows ranged from 6 to 10 hours. Weight change was a "
                "secondary outcome only.",
            ),
            _paper(
                "Meal frequency and appetite hormones",
                "Eating more frequent smaller meals did not change "
                "appetite hormone levels compared with three meals a day "
                "in this crossover study. Participants ate the same total "
                "calories in both conditions. Hunger ratings were similar.",
            ),
        ],
    },
    {
        "question": "What does the research say about screen time and adolescent sleep?",
        "expected_route": "evidence_review",
        "key_facts": ["later bedtimes", "shorter total sleep"],
        "fixture_papers": [
            _paper(
                "Screen time and sleep in adolescents: research summary",
                "Research on adolescents links evening screen time with "
                "later bedtimes and shorter total sleep. Teenagers who "
                "used screens in the last hour before bed took longer to "
                "fall asleep than those who did not. Daytime screen use "
                "showed weaker links with sleep measures.",
            ),
            _paper(
                "Social media use and mood in teenagers",
                "Teenagers who reported heavy social media use also "
                "reported more variable mood across the week. The survey "
                "could not separate cause from effect. Sleep was asked "
                "about but was not the main outcome.",
            ),
            _paper(
                "Physical activity levels in adolescents",
                "Only about a fifth of adolescents in the survey met "
                "daily activity guidelines. Active travel to school was "
                "the strongest predictor of meeting them. Screen habits "
                "were recorded as background information.",
            ),
        ],
    },
    {
        "question": (
            "How does spaced repetition compare with rereading for exam "
            "performance?"
        ),
        "expected_route": "comparison",
        "key_facts": ["25 percent higher", "several days"],
        "fixture_papers": [
            _paper(
                "Spaced repetition versus rereading in exam preparation",
                "Students who used spaced repetition scored about "
                "25 percent higher on delayed tests than students who "
                "reread the same material. The advantage grew when "
                "practice sessions were spread across several days "
                "instead of crammed into one sitting. Both groups studied "
                "for the same total time.",
                source="arxiv",
            ),
            _paper(
                "Highlighting and underlining as study strategies",
                "Highlighting alone produced small gains over no strategy "
                "in the reviewed experiments. Students often highlighted "
                "far more text than was useful. Combining highlighting "
                "with self-testing worked better.",
                source="arxiv",
            ),
            _paper(
                "Sleep and memory consolidation after learning",
                "A night of sleep after learning improved recall the "
                "next day compared with an equal period awake. The "
                "benefit was largest for material learned in the "
                "evening. Study strategy was not varied in this study.",
                source="arxiv",
            ),
        ],
    },
]
