using UnityEngine;
using UnityEngine.UI;

using System.Collections.Generic;
using TMPro;

public class BoltDetector : MonoBehaviour
{
    [Header("Models")]
    public Unity.InferenceEngine.ModelAsset boltModelAsset;      // best.onnx
    public Unity.InferenceEngine.ModelAsset toolModelAsset;      // best1.onnx
    [Range(0.3f, 0.9f)]
    public float confidenceThreshold = 0.5f;

    [Header("UI References")]
    public RectTransform overlayCanvas;
    public GameObject boundingBoxPrefab;

    [Header("Prerequisite UI")]
    public TextMeshProUGUI bolt1Status;
    public TextMeshProUGUI bolt2Status;
    public TextMeshProUGUI toolStatus;
    public TextMeshProUGUI readyBanner;
    public Image statusPanel;

    // Class names
    private string[] toolNames = {
        "car", "cat", "driller", "gasolin", "hammer",
        "hole_punch", "ring_spanner", "rope", "saw", "scale",
        "scissors", "screw", "screw_driver", "spanner", "tool_box",
        "water_tap", "wire_cutter", "wrench"
    };

    // Required tools for prerequisite check
    private HashSet<int> validToolIds = new HashSet<int> { 2, 4, 6, 12, 13, 17 };
    // driller=2, hammer=4, ring_spanner=6, screw_driver=12, spanner=13, wrench=17

    private const int REQUIRED_BOLTS = 2;
    private const int REQUIRED_FRAMES = 8;

    // Tracking
    private int boltFrameCount = 0;
    private int toolFrameCount = 0;
    private int confirmedBolts = 0;
    private bool toolConfirmed = false;
    private bool phase1Complete = false;

    // Models
    private Unity.InferenceEngine.Model boltModel;
    private Unity.InferenceEngine.Model toolModel;
    private Unity.InferenceEngine.Worker boltWorker;
    private Unity.InferenceEngine.Worker toolWorker;
    private WebCamTexture camTexture;
    private const int IMG_SIZE = 640;

    // Bounding box pools
    private GameObject[] boltBoxes = new GameObject[20];
    private GameObject[] toolBoxes = new GameObject[20];

    // Colors
    private readonly Color COL_PENDING = new Color(1f, 0.6f, 0f);
    private readonly Color COL_MISSING = new Color(1f, 0.2f, 0.2f);
    private readonly Color COL_OK = new Color(0.2f, 1f, 0.4f);
    private readonly Color COL_CYAN = new Color(0f, 0.8f, 1f);
    private readonly Color COL_YELLOW = new Color(1f, 0.8f, 0f);

    void Start()
    {
        // Load both models
        boltModel = Unity.InferenceEngine.ModelLoader.Load(boltModelAsset);
        toolModel = Unity.InferenceEngine.ModelLoader.Load(toolModelAsset);
        boltWorker = new Unity.InferenceEngine.Worker(boltModel, Unity.InferenceEngine.BackendType.GPUCompute);
        toolWorker = new Unity.InferenceEngine.Worker(toolModel, Unity.InferenceEngine.BackendType.GPUCompute);

        // Start camera
        WebCamDevice[] devices = WebCamTexture.devices;
        if (devices.Length > 0)
        {
            camTexture = new WebCamTexture(devices[0].name, 1280, 720);
            camTexture.Play();
        }

        // Spawn bounding box pools
        for (int i = 0; i < boltBoxes.Length; i++)
        {
            boltBoxes[i] = Instantiate(boundingBoxPrefab, overlayCanvas);
            boltBoxes[i].GetComponent<Image>().color = COL_CYAN;
            boltBoxes[i].SetActive(false);
        }
        for (int i = 0; i < toolBoxes.Length; i++)
        {
            toolBoxes[i] = Instantiate(boundingBoxPrefab, overlayCanvas);
            toolBoxes[i].GetComponent<Image>().color = COL_YELLOW;
            toolBoxes[i].SetActive(false);
        }

        // Init UI
        SetStatus(bolt1Status, "⬜ Bolt 1 — Scanning...", COL_PENDING);
        SetStatus(bolt2Status, "⬜ Bolt 2 — Scanning...", COL_PENDING);
        SetStatus(toolStatus, "⬜ Tool   — Scanning...", COL_PENDING);
        readyBanner.gameObject.SetActive(false);
    }

    void Update()
    {
        if (!phase1Complete && camTexture != null && camTexture.didUpdateThisFrame)
            RunInference();
    }

    void RunInference()
    {
        // Hide all boxes
        foreach (var b in boltBoxes) b.SetActive(false);
        foreach (var b in toolBoxes) b.SetActive(false);

        // Prepare frame
        RenderTexture rt = RenderTexture.GetTemporary(IMG_SIZE, IMG_SIZE);
        Graphics.Blit(camTexture, rt);
        Texture2D tex = new Texture2D(IMG_SIZE, IMG_SIZE, TextureFormat.RGB24, false);
        RenderTexture.active = rt;
        tex.ReadPixels(new Rect(0, 0, IMG_SIZE, IMG_SIZE), 0, 0);
        tex.Apply();
        RenderTexture.ReleaseTemporary(rt);

        float cw = overlayCanvas.rect.width;
        float ch = overlayCanvas.rect.height;

        // ── RUN BOLT MODEL ──
        using var boltInput = Unity.InferenceEngine.TextureConverter.ToTensor(tex, IMG_SIZE, IMG_SIZE, 3);
        boltWorker.Schedule(boltInput);
        var boltOutput = boltWorker.PeekOutput() as Unity.InferenceEngine.Tensor<float>;
        boltOutput.ReadbackAndClone();

        int boltsThisFrame = 0;
        int boltBoxIdx = 0;
        for (int i = 0; i < 300 && boltBoxIdx < boltBoxes.Length; i++)
        {
            float conf = boltOutput[0, i, 4];
            if (conf < confidenceThreshold) continue;
            boltsThisFrame++;
            DrawBox(boltBoxes, ref boltBoxIdx, boltOutput, i, cw, ch);
        }

        // ── RUN TOOL MODEL ──
        using var toolInput = Unity.InferenceEngine.TextureConverter.ToTensor(tex, IMG_SIZE, IMG_SIZE, 3);
        toolWorker.Schedule(toolInput);
        var toolOutput = toolWorker.PeekOutput() as Unity.InferenceEngine.Tensor<float>;
        toolOutput.ReadbackAndClone();

        bool toolThisFrame = false;
        int toolBoxIdx = 0;
        for (int i = 0; i < 300 && toolBoxIdx < toolBoxes.Length; i++)
        {
            float conf = toolOutput[0, i, 4];
            if (conf < confidenceThreshold) continue;
            int classId = Mathf.RoundToInt(toolOutput[0, i, 5]);
            if (!validToolIds.Contains(classId)) continue;
            toolThisFrame = true;
            DrawBox(toolBoxes, ref toolBoxIdx, toolOutput, i, cw, ch);
        }

        // ── UPDATE CHECKLIST ──
        if (boltsThisFrame >= 1) boltFrameCount++;
        if (boltsThisFrame >= 2 && confirmedBolts < 2)
        {
            confirmedBolts = 2;
            SetStatus(bolt1Status, "✅ Bolt 1 — Confirmed", COL_OK);
            SetStatus(bolt2Status, "✅ Bolt 2 — Confirmed", COL_OK);
        }
        else if (boltFrameCount >= REQUIRED_FRAMES && confirmedBolts < 1)
        {
            confirmedBolts = 1;
            SetStatus(bolt1Status, "✅ Bolt 1 — Confirmed", COL_OK);
            SetStatus(bolt2Status, "❌ Bolt 2 — MISSING", COL_MISSING);
        }
        else if (confirmedBolts == 0)
        {
            SetStatus(bolt1Status, "❌ Bolt 1 — MISSING", COL_MISSING);
            SetStatus(bolt2Status, "❌ Bolt 2 — MISSING", COL_MISSING);
        }

        if (toolThisFrame) toolFrameCount++;
        if (toolFrameCount >= REQUIRED_FRAMES && !toolConfirmed)
        {
            toolConfirmed = true;
            SetStatus(toolStatus, "✅ Tool — Confirmed", COL_OK);
        }
        else if (!toolConfirmed)
        {
            SetStatus(toolStatus, "❌ Tool — MISSING", COL_MISSING);
        }

        // ── PHASE 1 COMPLETE ──
        if (confirmedBolts >= REQUIRED_BOLTS && toolConfirmed)
            TriggerPhase1Complete();

        Destroy(tex);
    }

    void DrawBox(GameObject[] pool, ref int idx,
                 Unity.InferenceEngine.Tensor<float> output, int i, float cw, float ch)
    {
        float x = output[0, i, 0] / IMG_SIZE * cw - cw / 2f;
        float y = (1f - output[0, i, 1] / IMG_SIZE) * ch - ch / 2f;
        float w = output[0, i, 2] / IMG_SIZE * cw;
        float h = output[0, i, 3] / IMG_SIZE * ch;
        var rect = pool[idx].GetComponent<RectTransform>();
        rect.anchoredPosition = new Vector2(x, y);
        rect.sizeDelta = new Vector2(w, h);
        pool[idx].SetActive(true);
        idx++;
    }

    void TriggerPhase1Complete()
    {
        phase1Complete = true;
        foreach (var b in boltBoxes) b.SetActive(false);
        foreach (var b in toolBoxes) b.SetActive(false);
        SetStatus(bolt1Status, "✅ Bolt 1 — Confirmed", COL_OK);
        SetStatus(bolt2Status, "✅ Bolt 2 — Confirmed", COL_OK);
        SetStatus(toolStatus, "✅ Tool   — Confirmed", COL_OK);
        readyBanner.gameObject.SetActive(true);
        readyBanner.text = "✅ READY TO ASSEMBLE";
        readyBanner.color = COL_OK;
        if (statusPanel != null)
            statusPanel.color = new Color(0.1f, 0.4f, 0.1f, 0.8f);
        Debug.Log("Phase 1 Complete!");
    }

    void SetStatus(TextMeshProUGUI label, string text, Color color)
    {
        if (label == null) return;
        label.text = text;
        label.color = color;
    }

    void OnDestroy()
    {
        boltWorker?.Dispose();
        toolWorker?.Dispose();
        camTexture?.Stop();
    }
}