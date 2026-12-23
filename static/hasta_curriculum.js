const curriculum = document.querySelector("#hasta-curriculum");
const languageSelect = document.querySelector("#curriculum-language");

const interfaceText = {
  en: {
    back: "← Back to practice",
    "course-badge": "BHARATANATYAM · HASTA LEARNING",
    eyebrow: "LEARN THE HASTAS IN ORDER",
    title: "Hasta mudras",
    intro: "Study the traditional single-hand and combined-hand Hastas in order. Select a gesture supported by camera practice to practise it.",
    language: "Interface language",
    "single-hand": "SINGLE-HAND GESTURES",
    "asamyuta-title": "Asamyukta Hasta · 28",
    "asamyuta-description": "Learn each single-hand gesture in the order listed in your document.",
    "two-hand": "COMBINED / TWO-HAND GESTURES",
    "samyuta-title": "Samyukta Hasta · 24",
    "samyuta-description": "Continue with both-hand gestures in the order listed in your document.",
    recognized: "Available in live practice",
    "not-recognized": "Study lesson · live recognition model not trained for this Hasta",
    "practice-button": "Practice with camera →",
    pageTitle: "Hasta learning · Arunodaya",
  },
  sa: {
    back: "← अभ्यासाय प्रत्यागच्छतु",
    "course-badge": "भरतनाट्यम् · हस्ताध्ययनम्",
    eyebrow: "हस्तमुद्राः क्रमशः अधीयताम्",
    title: "हस्तमुद्राः",
    intro: "एकहस्त-संयुक्तहस्तमुद्राः क्रमशः अधीयताम्। प्रत्यक्षाभ्यासे समर्थितं हस्तं चिनुत।",
    language: "अन्तरफलकभाषा",
    "single-hand": "एकहस्तमुद्राः",
    "asamyuta-title": "असंयुक्तहस्ताः · २८",
    "asamyuta-description": "दस्तावेजे निर्दिष्टक्रमेण एकहस्तमुद्राः अधीयताम्।",
    "two-hand": "संयुक्तहस्तमुद्राः",
    "samyuta-title": "संयुक्तहस्ताः · २४",
    "samyuta-description": "दस्तावेजे निर्दिष्टक्रमेण उभयहस्तमुद्राः अधीयताम्।",
    recognized: "प्रत्यक्षाभ्यासे उपलब्धम्",
    "not-recognized": "अध्ययनपाठः · अस्य हस्तस्य प्रत्यक्षपरिचयाय प्रतिरूपं न प्रशिक्षितम्",
    "practice-button": "दूरदर्शिन्या अभ्यासः →",
    pageTitle: "हस्ताध्ययनम् · अरुणोदय",
  },
  kn: {
    back: "← ಅಭ್ಯಾಸಕ್ಕೆ ಹಿಂತಿರುಗಿ",
    "course-badge": "ಭರತನಾಟ್ಯ · ಹಸ್ತ ಕಲಿಕೆ",
    eyebrow: "ಹಸ್ತಗಳನ್ನು ಕ್ರಮವಾಗಿ ಕಲಿಯಿರಿ",
    title: "ಹಸ್ತಮುದ್ರೆಗಳು",
    intro: "ಒಂದು ಕೈಯ ಮತ್ತು ಎರಡೂ ಕೈಗಳ ಹಸ್ತಗಳನ್ನು ಕ್ರಮವಾಗಿ ಕಲಿಯಿರಿ. ಕ್ಯಾಮೆರಾ ಅಭ್ಯಾಸದಲ್ಲಿ ಬೆಂಬಲಿತವಾದ ಮುದ್ರೆಯನ್ನು ಆಯ್ಕೆಮಾಡಿ.",
    language: "ಇಂಟರ್ಫೇಸ್ ಭಾಷೆ",
    "single-hand": "ಒಂದು ಕೈಯ ಮುದ್ರೆಗಳು",
    "asamyuta-title": "ಅಸಂಯುಕ್ತ ಹಸ್ತಗಳು · 28",
    "asamyuta-description": "ನಿಮ್ಮ ದಾಖಲೆಯಲ್ಲಿ ನೀಡಿರುವ ಕ್ರಮದಲ್ಲಿ ಪ್ರತಿ ಒಂದು ಕೈಯ ಮುದ್ರೆಯನ್ನು ಕಲಿಯಿರಿ.",
    "two-hand": "ಎರಡೂ ಕೈಗಳ ಮುದ್ರೆಗಳು",
    "samyuta-title": "ಸಂಯುಕ್ತ ಹಸ್ತಗಳು · 24",
    "samyuta-description": "ನಿಮ್ಮ ದಾಖಲೆಯ ಕ್ರಮದಲ್ಲಿ ಎರಡೂ ಕೈಗಳ ಮುದ್ರೆಗಳನ್ನು ಮುಂದುವರಿಸಿ.",
    recognized: "ಲೈವ್ ಅಭ್ಯಾಸದಲ್ಲಿ ಲಭ್ಯ",
    "not-recognized": "ಕಲಿಕಾ ಪಾಠ · ಈ ಹಸ್ತಕ್ಕೆ ಲೈವ್ ಗುರುತಿಸುವಿಕೆ ಮಾದರಿ ತರಬೇತಿಯಾಗಿಲ್ಲ",
    "practice-button": "ಕ್ಯಾಮೆರಾದೊಂದಿಗೆ ಅಭ್ಯಾಸ →",
    pageTitle: "ಹಸ್ತ ಕಲಿಕೆ · ಅರುಣೋದಯ",
  },
};

function applyLanguage(language) {
  const messages = interfaceText[language] || interfaceText.en;
  curriculum.querySelectorAll("[data-i18n]").forEach((element) => {
    const message = messages[element.dataset.i18n];
    if (message) {
      element.textContent = message;
    }
  });
  languageSelect.setAttribute("aria-label", messages.language);
  curriculum.lang = language;
  document.title = messages.pageTitle;

  const url = new URL(window.location.href);
  url.searchParams.set("lang", language);
  window.history.replaceState({}, "", url);
}

if (curriculum && languageSelect) {
  applyLanguage(curriculum.dataset.language);
  languageSelect.addEventListener("change", () => {
    curriculum.dataset.language = languageSelect.value;
    applyLanguage(languageSelect.value);
  });
}
