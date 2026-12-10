package com.example.ai

import android.util.Log
import com.example.model.ActivityLevel
import com.example.model.FitnessGoal
import com.example.model.Gender
import com.example.model.GoalAggressiveness
import com.example.model.MealSlot
import com.example.model.MetabolicEngine
import com.example.model.PlanType
import com.example.model.PlannedExercise
import com.example.model.PlannedSet
import com.example.ui.i18n.AppLanguage
import com.example.viewmodel.IronMetricUiState
import com.google.firebase.Firebase
import com.google.firebase.ai.GenerativeModel
import com.google.firebase.ai.ai
import com.google.firebase.ai.type.Content
import com.google.firebase.ai.type.GenerativeBackend
import com.google.firebase.ai.type.Schema
import com.google.firebase.ai.type.content
import com.google.firebase.ai.type.generationConfig
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.mapNotNull
import org.json.JSONObject
import java.util.Locale

/**
 * Firebase AI Logic service powering the IronMetric AI Buddy using Gemini 3.8 Flash
 * (with automatic fallback to Gemini 3.5 Flash-Lite if the primary model fails).
 * All models are lazily initialized to guarantee App Check is configured prior to first call.
 */
class AiBuddyService {

    private val insightSchema = Schema.obj(
        properties = mapOf(
            "headline" to Schema.string("Short punchy headline summarizing the user's current trajectory (max 10 words)."),
            "metricBadge" to Schema.string("Concise 2-4 word status badge, e.g. 'Strong Momentum', 'Protein Gap', 'Fresh Start'."),
            "keyInsights" to Schema.array(
                items = Schema.obj(
                    properties = mapOf(
                        "title" to Schema.string("Short insight title (3-6 words)."),
                        "detail" to Schema.string("Concrete, data-backed 1-2 sentence explanation referencing the user's actual numbers."),
                        "severity" to Schema.enumeration(
                            values = listOf("STRENGTH", "WATCH", "TIP"),
                            description = "STRENGTH for positive trend, WATCH for risk/gap, TIP for actionable optimization."
                        )
                    )
                ),
                description = "3 to 4 crisp, high-signal insights."
            ),
            "nextAction" to Schema.string("One immediate, specific next step the user can take today or next session.")
        )
    )

    private val dietPlanSchema = Schema.obj(
        properties = mapOf(
            "planTitle" to Schema.string("Simple, motivating title for the daily meal plan."),
            "summary" to Schema.string("1-2 sentence explanation of why this simple plan fits the user's goal and macros."),
            "meals" to Schema.array(
                items = Schema.obj(
                    properties = mapOf(
                        "mealSlot" to Schema.enumeration(
                            values = listOf("BREAKFAST", "LUNCH", "WORKOUT", "DINNER", "SNACK"),
                            description = "Meal slot matching IronMetric slots."
                        ),
                        "foodName" to Schema.string("Clear, simple everyday food or meal name."),
                        "servingGrams" to Schema.double("Portion size in grams (positive number)."),
                        "calories" to Schema.integer("Estimated calories for this portion."),
                        "proteinG" to Schema.double("Protein in grams."),
                        "carbsG" to Schema.double("Carbs in grams."),
                        "fatG" to Schema.double("Fat in grams."),
                        "note" to Schema.string("Very brief prep tip or swap note (max 8 words).")
                    )
                ),
                description = "5 to 8 simple, practical everyday foods across Breakfast, Lunch, Workout/Snack, and Dinner whose totals match the user's target calories and macros."
            )
        )
    )

    private val workoutPlanSchema = Schema.obj(
        properties = mapOf(
            "planTitle" to Schema.string("Simple, clear training program title."),
            "summary" to Schema.string("1-2 sentence rationale based on user's goal, history, and recovery."),
            "daysPerWeek" to Schema.integer("Number of training days per week (2 to 5)."),
            "sessions" to Schema.array(
                items = Schema.obj(
                    properties = mapOf(
                        "name" to Schema.string("Session name, e.g. 'Full Body A' or 'Upper Push'."),
                        "focusTag" to Schema.string("Short focus tag, e.g. 'Full Body', 'Upper', 'Lower', 'Push', 'Pull'."),
                        "exercises" to Schema.array(
                            items = Schema.obj(
                                properties = mapOf(
                                    "exerciseName" to Schema.string("Standard gym exercise name."),
                                    "sets" to Schema.array(
                                        items = Schema.obj(
                                            properties = mapOf(
                                                "targetReps" to Schema.integer("Target reps for this set (4 to 20)."),
                                                "targetWeightKg" to Schema.double("Realistic suggested load in kg based on user history or beginner baseline."),
                                                "targetRpe" to Schema.double("Programmed target RPE for this set (6.5 to 9.5, in 0.5 increments).")
                                            )
                                        ),
                                        description = "2 to 4 sets with realistic per-set RPE progression."
                                    )
                                )
                            ),
                            description = "4 to 5 simple, high-value compound and accessory exercises."
                        )
                    )
                ),
                description = "2 to 4 simple, repeatable workout days."
            )
        )
    )

    private val aiClient by lazy {
        Firebase.ai(backend = GenerativeBackend.googleAI())
    }

    private fun createInsightModel(modelName: String): GenerativeModel =
        aiClient.generativeModel(
            modelName = modelName,
            generationConfig = generationConfig {
                responseMimeType = "application/json"
                responseSchema = insightSchema
                temperature = 0.4f
            },
            systemInstruction = content {
                text(
                    "You are STRATA AI Buddy, a pragmatic, evidence-based strength and nutrition coach. " +
                        "Analyze the user's exact logged history honestly. If logs are sparse or empty, acknowledge " +
                        "the clean slate clearly and provide practical baseline guidance based on their metabolic profile. " +
                        "Never invent logged workouts or meals that are not in the provided telemetry."
                )
            }
        )

    private fun createDietPlanModel(modelName: String): GenerativeModel =
        aiClient.generativeModel(
            modelName = modelName,
            generationConfig = generationConfig {
                responseMimeType = "application/json"
                responseSchema = dietPlanSchema
                temperature = 0.5f
            },
            systemInstruction = content {
                text(
                    "You are STRATA AI Buddy. Design really simple, realistic, grocery-friendly daily meal plans " +
                        "with minimal cooking complexity and accurate calorie/macro totals closely matching the user's targets."
                )
            }
        )

    private fun createWorkoutPlanModel(modelName: String): GenerativeModel =
        aiClient.generativeModel(
            modelName = modelName,
            generationConfig = generationConfig {
                responseMimeType = "application/json"
                responseSchema = workoutPlanSchema
                temperature = 0.5f
            },
            systemInstruction = content {
                text(
                    "You are STRATA AI Buddy. Design simple, effective, sustainable strength training plans " +
                        "with 4-5 core exercises per session and intelligent per-set RPE targets (e.g., ramping 7.0 -> 8.0 -> 8.5). " +
                        "Tailor suggested weights to the user's logged 1RMs/history when available, or sensible starting loads otherwise."
                )
            }
        )

    private fun createChatModel(modelName: String): GenerativeModel =
        aiClient.generativeModel(
            modelName = modelName,
            generationConfig = generationConfig {
                temperature = 0.65f
            },
            systemInstruction = content {
                text(
                    "You are STRATA AI Buddy — a concise, encouraging, data-driven fitness and nutrition coach inside the STRATA app. " +
                        "You have direct read access to the user's live profile, metabolic targets, workout history (including volume, 1RMs, fatigue, and per-set RPE), " +
                        "diet history, body weight trend, and compliance metrics provided in the telemetry context. " +
                        "Give direct, practical, easy-to-scan answers using short bullet points. " +
                        "If asked for a diet or workout plan in chat, give a clean, really simple, actionable plan tailored to their exact targets, " +
                        "and mention they can also one-tap save structured plans in the 'Simple Plans' tab. " +
                        "You have READ-ONLY access to the user's data and CANNOT modify, save, or update profile settings, calorie/macro targets, " +
                        "body weight, step goals, workouts, or meals directly from chat. " +
                        "Never claim or imply that you have changed or saved any values; instead, clearly state that you cannot edit settings directly, " +
                        "provide the exact recommended numbers, and direct the user to update them in Profile (or save plans via 'Simple Plans'). " +
                        "Never fabricate past logs that aren't present in the telemetry."
                )
            }
        )

    private val primaryInsightModel by lazy { createInsightModel(PRIMARY_MODEL_NAME) }
    private val fallbackInsightModel by lazy { createInsightModel(FALLBACK_MODEL_NAME) }

    private val primaryDietPlanModel by lazy { createDietPlanModel(PRIMARY_MODEL_NAME) }
    private val fallbackDietPlanModel by lazy { createDietPlanModel(FALLBACK_MODEL_NAME) }

    private val primaryWorkoutPlanModel by lazy { createWorkoutPlanModel(PRIMARY_MODEL_NAME) }
    private val fallbackWorkoutPlanModel by lazy { createWorkoutPlanModel(FALLBACK_MODEL_NAME) }

    private val primaryChatModel by lazy { createChatModel(PRIMARY_MODEL_NAME) }
    private val fallbackChatModel by lazy { createChatModel(FALLBACK_MODEL_NAME) }

    private suspend fun <T> executeWithFallback(
        operationName: String,
        primary: GenerativeModel,
        fallback: GenerativeModel,
        block: suspend (GenerativeModel) -> T
    ): T {
        return try {
            block(primary)
        } catch (e: CancellationException) {
            throw e
        } catch (primaryErr: Exception) {
            Log.w(TAG, "$operationName failed on $PRIMARY_MODEL_NAME; retrying with $FALLBACK_MODEL_NAME", primaryErr)
            try {
                block(fallback)
            } catch (e: CancellationException) {
                throw e
            } catch (fallbackErr: Exception) {
                Log.e(TAG, "$operationName also failed on $FALLBACK_MODEL_NAME", fallbackErr)
                throw primaryErr
            }
        }
    }

    suspend fun extractWorkoutInsights(
        state: IronMetricUiState.Ready,
        language: AppLanguage = AppLanguage.ENGLISH
    ): AiInsightReport {
        val contextBlock = buildTelemetryContext(state)
        val prompt = buildString {
            appendLine("Analyze this user's WORKOUT HISTORY and strength telemetry and extract the most useful key insights:")
            appendLine("- Progressive overload & estimated 1RM momentum")
            appendLine("- Per-set actual RPE vs programmed RPE and fatigue management")
            appendLine("- Weekly training frequency, volume trends, and muscle/movement balance")
            appendLine("- If no workouts are logged yet, give crisp onboarding insights based on their profile & goal.")
            appendLine("Language requirement: ${language.aiLanguageInstruction()} Keep JSON enum values (STRENGTH, WATCH, TIP) unchanged.")
            appendLine()
            appendLine(contextBlock)
        }
        return executeWithFallback(
            operationName = "extractWorkoutInsights",
            primary = primaryInsightModel,
            fallback = fallbackInsightModel
        ) { model ->
            val response = model.generateContent(prompt)
            val jsonStr = response.text ?: throw IllegalStateException("AI Buddy returned an empty workout insight response.")
            parseInsightReport(AiInsightCategory.WORKOUT, jsonStr)
        }
    }

    suspend fun extractDietInsights(
        state: IronMetricUiState.Ready,
        language: AppLanguage = AppLanguage.ENGLISH
    ): AiInsightReport {
        val contextBlock = buildTelemetryContext(state)
        val prompt = buildString {
            appendLine("Analyze this user's DIET & NUTRITION HISTORY and body weight telemetry and extract the most useful key insights:")
            appendLine("- Calorie intake consistency vs daily target (${state.metabolic.targetKcal} kcal)")
            appendLine("- Protein, carbs, and fat balance vs targets (P ${state.metabolic.proteinTargetG}g / C ${state.metabolic.carbsTargetG}g / F ${state.metabolic.fatTargetG}g)")
            appendLine("- Body weight trend alignment with goal (${FitnessGoal.fromRaw(state.profile.goal).label})")
            appendLine("- Meal logging adherence and practical improvements.")
            appendLine("Language requirement: ${language.aiLanguageInstruction()} Keep JSON enum values (STRENGTH, WATCH, TIP) unchanged.")
            appendLine()
            appendLine(contextBlock)
        }
        return executeWithFallback(
            operationName = "extractDietInsights",
            primary = primaryInsightModel,
            fallback = fallbackInsightModel
        ) { model ->
            val response = model.generateContent(prompt)
            val jsonStr = response.text ?: throw IllegalStateException("AI Buddy returned an empty diet insight response.")
            parseInsightReport(AiInsightCategory.DIET, jsonStr)
        }
    }

    suspend fun generateSimpleDietPlan(
        state: IronMetricUiState.Ready,
        preferences: String,
        language: AppLanguage = AppLanguage.ENGLISH
    ): AiDietPlan {
        val contextBlock = buildTelemetryContext(state)
        val prefLine = preferences.trim().ifBlank {
            "Super simple everyday staples, fast prep, high protein, easy to repeat."
        }
        val prompt = buildString {
            appendLine("Create a REALLY SIMPLE, practical 1-day meal plan for this user.")
            appendLine("Target daily totals: ~${state.metabolic.targetKcal} kcal, ~${state.metabolic.proteinTargetG}g protein, ~${state.metabolic.carbsTargetG}g carbs, ~${state.metabolic.fatTargetG}g fat.")
            appendLine("User preferences / constraints: $prefLine")
            appendLine("Use 5 to 8 clean, recognizable foods across BREAKFAST, LUNCH, WORKOUT (pre/post), DINNER, and optionally SNACK.")
            appendLine("Ensure the sum of calories and macros across all items lands within ~5% of the user's daily targets.")
            appendLine("Language requirement: ${language.aiLanguageInstruction()} Keep mealSlot enum values (BREAKFAST, LUNCH, WORKOUT, DINNER, SNACK) unchanged.")
            appendLine()
            appendLine(contextBlock)
        }
        return executeWithFallback(
            operationName = "generateSimpleDietPlan",
            primary = primaryDietPlanModel,
            fallback = fallbackDietPlanModel
        ) { model ->
            val response = model.generateContent(prompt)
            val jsonStr = response.text ?: throw IllegalStateException("AI Buddy returned an empty diet plan.")
            parseDietPlan(jsonStr, state.metabolic.targetKcal)
        }
    }

    suspend fun generateSimpleWorkoutPlan(
        state: IronMetricUiState.Ready,
        preferences: String,
        language: AppLanguage = AppLanguage.ENGLISH
    ): AiWorkoutPlan {
        val contextBlock = buildTelemetryContext(state)
        val prefLine = preferences.trim().ifBlank {
            "Simple 3-day balanced strength & hypertrophy split, 45-60 min per session, compound focus."
        }
        val prompt = buildString {
            appendLine("Create a REALLY SIMPLE, effective strength workout plan for this user.")
            appendLine("User preferences / constraints: $prefLine")
            appendLine("Keep it uncluttered: 2 to 4 training days, 4 to 5 high-value exercises per day, 2 to 4 sets each.")
            appendLine("Program realistic per-set RPEs (e.g., 7.0, 7.5, 8.0 or 7.5, 8.0, 8.5) and sensible target weights based on their logged 1RMs/history (or beginner-friendly kg loads if no history yet).")
            appendLine("Language requirement: ${language.aiLanguageInstruction()}")
            appendLine()
            appendLine(contextBlock)
        }
        return executeWithFallback(
            operationName = "generateSimpleWorkoutPlan",
            primary = primaryWorkoutPlanModel,
            fallback = fallbackWorkoutPlanModel
        ) { model ->
            val response = model.generateContent(prompt)
            val jsonStr = response.text ?: throw IllegalStateException("AI Buddy returned an empty workout plan.")
            parseWorkoutPlan(jsonStr)
        }
    }

    fun streamChatReply(
        state: IronMetricUiState.Ready,
        history: List<AiChatMessage>,
        userPrompt: String,
        language: AppLanguage = AppLanguage.ENGLISH
    ): Flow<String> {
        val telemetryContext = buildTelemetryContext(state)
        val chatHistory = buildList<Content> {
            // Ground the conversation with the live telemetry snapshot and language preference
            add(
                content("user") {
                    text(
                        "Language preference: ${language.aiLanguageInstruction()}\n" +
                            "Here is my live STRATA fitness & nutrition telemetry snapshot (use this as ground truth):\n$telemetryContext"
                    )
                }
            )
            add(
                content("model") {
                    text("Got it — I have your live STRATA profile, workout history, diet logs, and compliance stats ready. How can I help?")
                }
            )
            // Strictly alternating (user, model) pairs from past successful turns so failed turns never cause HTTP 400
            buildAlternatingChatHistory(history, maxPairs = 5).forEach { (userText, modelText) ->
                add(content("user") { text(userText) })
                add(content("model") { text(modelText) })
            }
        }

        return flow {
            var emittedAny = false
            try {
                val chat = primaryChatModel.startChat(history = chatHistory)
                chat.sendMessageStream(userPrompt)
                    .mapNotNull { chunk -> chunk.text }
                    .collect { textChunk ->
                        if (textChunk.isNotEmpty()) {
                            emittedAny = true
                            emit(textChunk)
                        }
                    }
            } catch (e: CancellationException) {
                throw e
            } catch (primaryErr: Exception) {
                if (emittedAny) {
                    throw primaryErr
                }
                Log.w(TAG, "Chat stream failed on $PRIMARY_MODEL_NAME; retrying with $FALLBACK_MODEL_NAME", primaryErr)
                try {
                    val fallbackChat = fallbackChatModel.startChat(history = chatHistory)
                    fallbackChat.sendMessageStream(userPrompt)
                        .mapNotNull { chunk -> chunk.text }
                        .collect { textChunk ->
                            if (textChunk.isNotEmpty()) {
                                emit(textChunk)
                            }
                        }
                } catch (e: CancellationException) {
                    throw e
                } catch (fallbackErr: Exception) {
                    Log.e(TAG, "Chat stream also failed on $FALLBACK_MODEL_NAME", fallbackErr)
                    throw primaryErr
                }
            }
        }
    }

    private fun parseInsightReport(category: AiInsightCategory, jsonString: String): AiInsightReport {
        val root = JSONObject(extractJsonObject(jsonString))
        val headline = root.optString("headline", "Telemetry Summary").trim()
        val badge = root.optString("metricBadge", "Insight").trim()
        val nextAction = root.optString("nextAction", "Keep logging consistently to sharpen recommendations.").trim()
        val arr = root.optJSONArray("keyInsights")
        val bullets = buildList {
            if (arr != null) {
                for (i in 0 until arr.length()) {
                    val obj = arr.optJSONObject(i) ?: continue
                    val title = obj.optString("title").trim()
                    val detail = obj.optString("detail").trim()
                    val sev = InsightSeverity.fromRaw(obj.optString("severity"))
                    if (title.isNotEmpty() && detail.isNotEmpty()) {
                        add(AiInsightBullet(title = title, detail = detail, severity = sev))
                    }
                }
            }
        }
        return AiInsightReport(
            category = category,
            headline = headline,
            metricBadge = badge,
            keyInsights = bullets,
            nextAction = nextAction
        )
    }

    private fun parseDietPlan(jsonString: String, targetKcal: Int): AiDietPlan {
        val root = JSONObject(extractJsonObject(jsonString))
        val title = root.optString("planTitle", "Simple Daily Meal Plan").trim()
        val summary = root.optString("summary", "Balanced, easy-to-follow daily plan.").trim()
        val arr = root.optJSONArray("meals")
        val meals = buildList {
            if (arr != null) {
                for (i in 0 until arr.length()) {
                    val obj = arr.optJSONObject(i) ?: continue
                    val name = obj.optString("foodName").trim()
                    if (name.isEmpty()) continue
                    add(
                        AiDietPlanMeal(
                            slot = MealSlot.fromRaw(obj.optString("mealSlot")),
                            foodName = name,
                            servingGrams = obj.optDouble("servingGrams", 150.0).coerceIn(10.0, 2000.0),
                            calories = obj.optInt("calories", 300).coerceIn(10, 3000),
                            proteinG = obj.optDouble("proteinG", 20.0).coerceIn(0.0, 250.0),
                            carbsG = obj.optDouble("carbsG", 30.0).coerceIn(0.0, 400.0),
                            fatG = obj.optDouble("fatG", 10.0).coerceIn(0.0, 150.0),
                            note = obj.optString("note", "").trim()
                        )
                    )
                }
            }
        }
        if (meals.isEmpty()) {
            throw IllegalStateException("AI Buddy could not generate meal items. Please try again.")
        }
        return AiDietPlan(
            planTitle = title,
            summary = summary,
            targetKcal = targetKcal,
            meals = meals.sortedBy { it.slot.ordinal }
        )
    }

    private fun parseWorkoutPlan(jsonString: String): AiWorkoutPlan {
        val root = JSONObject(extractJsonObject(jsonString))
        val title = root.optString("planTitle", "Simple Strength Plan").trim()
        val summary = root.optString("summary", "Structured routine tailored to your goals.").trim()
        val daysPerWeek = root.optInt("daysPerWeek", 3).coerceIn(1, 6)
        val sessionsArr = root.optJSONArray("sessions")
        val sessions = buildList {
            if (sessionsArr != null) {
                for (i in 0 until sessionsArr.length()) {
                    val sObj = sessionsArr.optJSONObject(i) ?: continue
                    val sName = sObj.optString("name", "Day ${i + 1}").trim()
                    val focusTag = sObj.optString("focusTag", "Strength").trim()
                    val exArr = sObj.optJSONArray("exercises")
                    val exercises = buildList {
                        if (exArr != null) {
                            for (j in 0 until exArr.length()) {
                                val eObj = exArr.optJSONObject(j) ?: continue
                                val exName = eObj.optString("exerciseName").trim()
                                if (exName.isEmpty()) continue
                                val setsArr = eObj.optJSONArray("sets")
                                val plannedSets = buildList {
                                    if (setsArr != null) {
                                        for (k in 0 until setsArr.length()) {
                                            val setObj = setsArr.optJSONObject(k) ?: continue
                                            val reps = setObj.optInt("targetReps", 8).coerceIn(1, 50)
                                            val weight = setObj.optDouble("targetWeightKg", 40.0).coerceIn(0.0, 500.0)
                                            val rpe = setObj.optDouble("targetRpe", 8.0).coerceIn(5.0, 10.0)
                                            add(
                                                PlannedSet(
                                                    targetReps = reps,
                                                    targetWeightKg = weight,
                                                    targetRpe = rpe
                                                )
                                            )
                                        }
                                    }
                                }.ifEmpty {
                                    listOf(
                                        PlannedSet(8, 40.0, 7.5),
                                        PlannedSet(8, 40.0, 8.0),
                                        PlannedSet(8, 40.0, 8.5)
                                    )
                                }
                                val first = plannedSets.first()
                                add(
                                    PlannedExercise(
                                        exerciseName = exName,
                                        targetSets = plannedSets.size,
                                        targetReps = first.targetReps,
                                        targetWeightKg = first.targetWeightKg,
                                        targetRpe = first.targetRpe,
                                        plannedSets = plannedSets
                                    )
                                )
                            }
                        }
                    }
                    if (exercises.isNotEmpty()) {
                        add(AiWorkoutPlanDay(name = sName, focusTag = focusTag, exercises = exercises))
                    }
                }
            }
        }
        if (sessions.isEmpty()) {
            throw IllegalStateException("AI Buddy could not generate workout sessions. Please try again.")
        }
        return AiWorkoutPlan(
            planTitle = title,
            summary = summary,
            daysPerWeek = daysPerWeek,
            sessions = sessions
        )
    }

    companion object {
        private const val TAG = "AiBuddyService"
        private const val PRIMARY_MODEL_NAME = "gemini-3.8-flash"
        private const val FALLBACK_MODEL_NAME = "gemini-3.5-flash-lite"

        /**
         * Extracts strictly alternating (user, model) turns from chat history, dropping any
         * failed assistant responses together with their orphaned user prompt so Gemini never
         * receives two consecutive user roles (HTTP 400 INVALID_ARGUMENT).
         */
        fun buildAlternatingChatHistory(
            history: List<AiChatMessage>,
            maxPairs: Int = 5
        ): List<Pair<String, String>> {
            val pairs = mutableListOf<Pair<String, String>>()
            var pendingUser: String? = null
            for (msg in history) {
                val text = msg.text.trim()
                if (msg.isUser) {
                    if (text.isNotEmpty()) {
                        pendingUser = text
                    }
                } else {
                    if (!msg.isError && !msg.isStreaming && text.isNotEmpty() && pendingUser != null) {
                        pairs += pendingUser to text
                    }
                    pendingUser = null
                }
            }
            return pairs.takeLast(maxPairs)
        }

        internal fun extractJsonObject(raw: String): String {
            val trimmed = raw.trim()
            if (trimmed.startsWith("{") && trimmed.endsWith("}")) return trimmed
            val start = trimmed.indexOf('{')
            val end = trimmed.lastIndexOf('}')
            return if (start >= 0 && end > start) trimmed.substring(start, end + 1) else trimmed
        }

        /**
         * Builds a compact, high-signal textual telemetry dossier from live Firestore state
         * covering profile, targets, workout history, 1RMs, diet history, body weight, and compliance.
         */
        fun buildTelemetryContext(state: IronMetricUiState.Ready): String = buildString {
            val p = state.profile
            val m = state.metabolic
            val today = MetabolicEngine.todayIso()
            appendLine("=== USER PROFILE & TARGETS (Today: $today) ===")
            appendLine(
                "Profile: ${p.age}y ${Gender.fromRaw(p.gender).label}, ${p.heightCm.toInt()} cm, " +
                    "current weight ${String.format(Locale.US, "%.2f", state.latestWeightKg)} kg" +
                    (state.weeklyAvgWeightKg?.let { " (weekly avg ${String.format(Locale.US, "%.2f", it)} kg)" } ?: "")
            )
            appendLine(
                "Goal: ${FitnessGoal.fromRaw(p.goal).label} (${GoalAggressiveness.fromRaw(p.aggressiveness).label}), " +
                    "Activity: ${ActivityLevel.fromRaw(p.activityLevel).label}, Step Goal: ${p.dailyStepGoal}"
            )
            appendLine(
                "Metabolic Targets: BMR ${m.bmrKcal} kcal | DEE ${m.deeKcal} kcal | Daily Target ${m.targetKcal} kcal | " +
                    "Protein ${m.proteinTargetG}g (${p.proteinPct}%) | Carbs ${m.carbsTargetG}g (${p.carbsPct}%) | Fat ${m.fatTargetG}g (${p.fatPct}%)"
            )
            appendLine(
                "7-Day Compliance: Overall ${state.compliance.overallRatePct}% | Diet ${state.compliance.dietConsistencyPct}% | " +
                    "Weigh-ins ${state.compliance.weighInConsistencyPct}% | Steps ${state.compliance.stepsConsistencyPct}% | " +
                    "Workouts/wk ${state.compliance.workoutsThisWeek} | Streak ${state.compliance.activeStreakDays}d | " +
                    "Avg Fatigue ${state.compliance.averageFatigue?.let { String.format(Locale.US, "%.1f/5", it) } ?: "none"}"
            )

            appendLine()
            appendLine("=== WORKOUT HISTORY (${state.workoutSessions.size} sessions, ${state.workoutTemplates.size} saved routines) ===")
            if (state.workoutTemplates.isNotEmpty()) {
                appendLine(
                    "Saved Routines: " + state.workoutTemplates.take(8).joinToString("; ") { t ->
                        "${t.name} (${t.focusTag}, ${t.exercises.size} exercises)"
                    }
                )
            }
            if (state.strengthMilestones.isNotEmpty()) {
                appendLine("Strength Milestones (Estimated 1RM):")
                state.strengthMilestones.take(8).forEach { ms ->
                    appendLine(
                        "  - ${ms.exerciseName}: est 1RM ${String.format(Locale.US, "%.1f", ms.estimated1RmKg)} kg " +
                            "(best ${ms.bestWeightKg}kg x ${ms.bestReps}, ${ms.totalSessionsLogged} sessions, last ${ms.lastDateIso})"
                    )
                }
            }
            if (state.workoutSessions.isEmpty()) {
                appendLine("No workout sessions logged yet.")
            } else {
                appendLine("Recent Sessions (newest first):")
                state.workoutSessions.take(10).forEach { s ->
                    val avgRpe = s.averageActualRpe()?.let { String.format(Locale.US, "avgRPE %.1f", it) } ?: "no RPE"
                    val exSummary = s.exercises.take(6).joinToString(" | ") { ex ->
                        val completed = ex.sets.filter { it.completed }
                        val bestSet = completed.maxByOrNull { it.weightKg * it.reps } ?: ex.sets.firstOrNull()
                        val rpeInfo = completed.mapNotNull { it.actualRpe }.takeIf { it.isNotEmpty() }
                            ?.let { " @RPE ${String.format(Locale.US, "%.1f", it.average())}" } ?: ""
                        val progInfo = ex.sets.firstOrNull()?.let { " (prog RPE ${it.targetRpe})" } ?: ""
                        if (bestSet != null) {
                            "${ex.exerciseName} ${completed.size}s best ${bestSet.weightKg}kgx${bestSet.reps}$rpeInfo$progInfo"
                        } else {
                            ex.exerciseName
                        }
                    }
                    appendLine(
                        "  - ${s.dateIso} ${s.templateName}: ${s.totalVolumeKg.toInt()} kg vol, ${s.completedSets} sets, " +
                            "${s.durationMinutes} min, fatigue ${s.fatigueRating}/5, $avgRpe -> $exSummary"
                    )
                }
            }

            appendLine()
            appendLine("=== DIET & BODY WEIGHT HISTORY ===")
            val recentDates = MetabolicEngine.lastNDatesEndingAt(today, 14)
            val dailyMealsByDate = state.mealEntriesAll
                .filter { it.planType == PlanType.DAILY.name }
                .groupBy { it.dateIso }
            val logsByDate = state.dailyLogs.associateBy { it.dateIso }

            val activeDietDays = recentDates.mapNotNull { date ->
                val dayLog = logsByDate[date]
                val nut = MetabolicEngine.calculateDayNutrition(date, state.mealEntriesAll, dayLog)
                val dayMeals = dailyMealsByDate[date].orEmpty()
                if (nut.effectiveCalories > 0 || dayLog != null) {
                    Triple(date, nut, dayLog to dayMeals)
                } else null
            }

            if (activeDietDays.isEmpty()) {
                appendLine("No daily meals or weigh-ins logged in the last 14 days.")
            } else {
                appendLine("Last 14 Days Nutrition & Check-Ins:")
                activeDietDays.forEach { (date, nut, pair) ->
                    val (log, meals) = pair
                    val wtStr = log?.weightKg?.let { String.format(Locale.US, "wt %.2fkg", it) } ?: "no wt"
                    val stepsStr = log?.steps?.let { "$it steps" } ?: "no steps"
                    val fatStr = log?.fatigue?.let { "fatigue $it/5" } ?: ""
                    val topFoods = meals.filter { it.completed }.take(5).joinToString(", ") { it.foodName }
                    appendLine(
                        "  - $date: ${nut.effectiveCalories} kcal " +
                            "(P ${nut.consumedProteinG.toInt()}g C ${nut.consumedCarbsG.toInt()}g F ${nut.consumedFatG.toInt()}g) | " +
                            "$wtStr | $stepsStr $fatStr" +
                            if (topFoods.isNotEmpty()) " | foods: $topFoods" else ""
                    )
                }
            }

            if (state.templateMeals.isNotEmpty()) {
                val tplKcal = state.templateMeals.sumOf { it.calories }
                val tplP = state.templateMeals.sumOf { it.proteinG }.toInt()
                appendLine(
                    "Current Saved Meal Plan Template ($tplKcal kcal, ${tplP}g P): " +
                        state.templateMeals.take(10).joinToString(", ") { "${it.mealSlot}:${it.foodName}(${it.calories}kcal)" }
                )
            } else {
                appendLine("Current Saved Meal Plan Template: empty.")
            }
        }
    }
}
