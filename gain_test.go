package audio

import (
	"math"
	"reflect"
	"testing"
)

// float64SlicesEqual reports whether two float64 slices are exactly equal.
func float64SlicesEqual(a, b []float64) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// float32SlicesAlmostEqual compares two float32 slices within a tolerance.
func float32SlicesAlmostEqual(t *testing.T, got, want []float32, tolerance float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("length mismatch: got %d samples, want %d", len(got), len(want))
	}
	for i := range got {
		if math.Abs(float64(got[i]-want[i])) > tolerance {
			t.Errorf("sample %d = %v, want %v (tolerance %v)", i, got[i], want[i], tolerance)
		}
	}
}

// Test the exact example from the specification: mono [0,1,1,1] with a gain
// of 0 at frame 0 and 1 at frame 2 must produce [0,0.5,1,1].
func TestFloatBuffer_ApplyGain_specExample(t *testing.T) {
	envelope, err := NewGainEnvelope(GainLinear, []GainPoint{
		{Frame: 0, Value: 0},
		{Frame: 2, Value: 1},
	})
	if err != nil {
		t.Fatalf("NewGainEnvelope returned an unexpected error: %v", err)
	}
	buf := &FloatBuffer{
		Format: FormatMono44100,
		Data:   []float64{0, 1, 1, 1},
	}

	out, err := buf.ApplyGain(envelope, 0)
	if err != nil {
		t.Fatalf("ApplyGain returned an unexpected error: %v", err)
	}
	want := []float64{0, 0.5, 1, 1}
	if !float64SlicesEqual(out.Data, want) {
		t.Errorf("got %v, want %v", out.Data, want)
	}
}

// Both channels must share the same gain timeline.
func TestApplyGain_stereoSharesTimeline(t *testing.T) {
	envelope, err := NewGainEnvelope(GainLinear, []GainPoint{
		{Frame: 0, Value: 0},
		{Frame: 2, Value: 1},
	})
	if err != nil {
		t.Fatalf("NewGainEnvelope returned an unexpected error: %v", err)
	}
	// 3 stereo frames, all samples equal to 1.
	buf := &FloatBuffer{
		Format: FormatStereo44100,
		Data:   []float64{1, 1, 1, 1, 1, 1},
	}

	out, err := buf.ApplyGain(envelope, 0)
	if err != nil {
		t.Fatalf("ApplyGain returned an unexpected error: %v", err)
	}
	want := []float64{0, 0, 0.5, 0.5, 1, 1}
	if !float64SlicesEqual(out.Data, want) {
		t.Errorf("got %v, want %v", out.Data, want)
	}
}

// Applying an envelope on a whole buffer and on any partition of it must be
// sample identical, including when a control point sits exactly on a chunk
// boundary.
func TestApplyGain_chunkConsistency(t *testing.T) {
	envelope, err := NewGainEnvelope(GainLinear, []GainPoint{
		{Frame: 0, Value: 0.2},
		{Frame: 2, Value: 1}, // control point exactly on the chunk boundary
		{Frame: 5, Value: 0.4},
	})
	if err != nil {
		t.Fatalf("NewGainEnvelope returned an unexpected error: %v", err)
	}
	// 8 mono frames.
	data := []float64{1, 1, 1, 1, 1, 1, 1, 1}
	whole := &FloatBuffer{Format: FormatMono44100, Data: data}

	wholeOut, err := whole.ApplyGain(envelope, 0)
	if err != nil {
		t.Fatalf("whole ApplyGain returned an unexpected error: %v", err)
	}

	chunkSizes := []int{1, 2, 3, 4, 5, 7, 8}
	for _, chunkSize := range chunkSizes {
		t.Run("chunk size", func(t *testing.T) {
			stitched := make([]float64, 0, len(data))
			for start := 0; start < len(data); start += chunkSize {
				end := start + chunkSize
				if end > len(data) {
					end = len(data)
				}
				chunk := &FloatBuffer{
					Format: FormatMono44100,
					Data:   append([]float64(nil), data[start:end]...),
				}
				out, err := chunk.ApplyGain(envelope, start)
				if err != nil {
					t.Fatalf("chunk ApplyGain returned an unexpected error: %v", err)
				}
				stitched = append(stitched, out.Data...)
			}
			if !float64SlicesEqual(stitched, wholeOut.Data) {
				t.Errorf("chunk size %d: stitched %v, want whole %v", chunkSize, stitched, wholeOut.Data)
			}
		})
	}
}

// Chunk consistency must hold for stereo data as well, with the boundary
// frame counted in exactly one of the chunks.
func TestApplyGain_stereoChunkConsistency(t *testing.T) {
	envelope, err := NewGainEnvelope(GainLinear, []GainPoint{
		{Frame: 1, Value: 0},
		{Frame: 3, Value: 1},
	})
	if err != nil {
		t.Fatalf("NewGainEnvelope returned an unexpected error: %v", err)
	}
	// 6 stereo frames.
	data := make([]float64, 12)
	for i := range data {
		data[i] = 1
	}
	whole := &FloatBuffer{Format: FormatStereo44100, Data: data}
	wholeOut, err := whole.ApplyGain(envelope, 0)
	if err != nil {
		t.Fatalf("whole ApplyGain returned an unexpected error: %v", err)
	}

	for _, chunkFrames := range []int{1, 2, 3, 6} {
		stitched := make([]float64, 0, len(data))
		for startFrame := 0; startFrame < 6; startFrame += chunkFrames {
			endFrame := startFrame + chunkFrames
			if endFrame > 6 {
				endFrame = 6
			}
			chunk := &FloatBuffer{
				Format: FormatStereo44100,
				Data:   append([]float64(nil), data[startFrame*2:endFrame*2]...),
			}
			out, err := chunk.ApplyGain(envelope, startFrame)
			if err != nil {
				t.Fatalf("chunk ApplyGain returned an unexpected error: %v", err)
			}
			stitched = append(stitched, out.Data...)
		}
		if !float64SlicesEqual(stitched, wholeOut.Data) {
			t.Errorf("chunk of %d frames: stitched %v, want whole %v", chunkFrames, stitched, wholeOut.Data)
		}
	}
}

// Before the first control point and after the last one, the gain holds the
// nearest end value. This also covers chunks starting after the last point.
func TestGainEnvelope_ValueAt_holdsEndValues(t *testing.T) {
	envelope, err := NewGainEnvelope(GainLinear, []GainPoint{
		{Frame: 2, Value: 0.25},
		{Frame: 4, Value: 0.75},
	})
	if err != nil {
		t.Fatalf("NewGainEnvelope returned an unexpected error: %v", err)
	}

	cases := []struct {
		frame int
		want  float64
	}{
		{frame: -5, want: 0.25}, // before the start, clamped to the first value
		{frame: 0, want: 0.25},
		{frame: 1, want: 0.25},
		{frame: 2, want: 0.25},
		{frame: 3, want: 0.5},
		{frame: 4, want: 0.75},
		{frame: 5, want: 0.75}, // after the end, holds the last value
		{frame: 100, want: 0.75},
	}
	for _, tc := range cases {
		if got := envelope.ValueAt(tc.frame); got != tc.want {
			t.Errorf("ValueAt(%d) = %v, want %v", tc.frame, got, tc.want)
		}
	}

	// A chunk located entirely past the last point keeps the tail gain.
	tail := &FloatBuffer{Format: FormatMono44100, Data: []float64{2, 2}}
	out, err := tail.ApplyGain(envelope, 8)
	if err != nil {
		t.Fatalf("ApplyGain returned an unexpected error: %v", err)
	}
	if want := []float64{1.5, 1.5}; !float64SlicesEqual(out.Data, want) {
		t.Errorf("tail chunk = %v, want %v", out.Data, want)
	}
}

// Decibel control points are converted to linear multipliers and interpolated
// in the linear domain.
func TestApplyGain_decibelEnvelope(t *testing.T) {
	// 0dB -> 1.0 at frame 0, -6dB -> ~0.5 at frame 2.
	envelope, err := NewGainEnvelope(GainDecibel, []GainPoint{
		{Frame: 0, Value: 0},
		{Frame: 2, Value: -6},
	})
	if err != nil {
		t.Fatalf("NewGainEnvelope returned an unexpected error: %v", err)
	}
	if got := envelope.ValueAt(0); math.Abs(got-1) > 1e-15 {
		t.Errorf("0dB = %v, want 1", got)
	}
	if got := envelope.ValueAt(2); math.Abs(got-0.5011872336272724) > 1e-15 {
		t.Errorf("-6dB = %v, want ~0.5012", got)
	}

	buf := &FloatBuffer{Format: FormatMono44100, Data: []float64{1, 1, 1, 1}}
	out, err := buf.ApplyGain(envelope, 0)
	if err != nil {
		t.Fatalf("ApplyGain returned an unexpected error: %v", err)
	}
	halfDb := math.Pow(10, -6.0/20)
	want := []float64{1, (1 + halfDb) / 2, halfDb, halfDb}
	for i := range want {
		if math.Abs(out.Data[i]-want[i]) > 1e-15 {
			t.Errorf("sample %d = %v, want %v", i, out.Data[i], want[i])
		}
	}
}

// Integer samples are scaled, rounded half away from zero and clipped to the
// range of their source bit depth.
func TestIntBuffer_ApplyGain_scalingAndClipping(t *testing.T) {
	envelope, err := NewGainEnvelope(GainLinear, []GainPoint{
		{Frame: 0, Value: 0},
		{Frame: 2, Value: 1},
	})
	if err != nil {
		t.Fatalf("NewGainEnvelope returned an unexpected error: %v", err)
	}
	// 16 bit mono buffer: gains 0, 0.5, 1, 1 applied to [100, 100, 100, 100].
	buf := &IntBuffer{
		Format:         FormatMono44100,
		SourceBitDepth: 16,
		Data:           []int{100, 100, 100, 100},
	}
	out, err := buf.ApplyGain(envelope, 0)
	if err != nil {
		t.Fatalf("ApplyGain returned an unexpected error: %v", err)
	}
	if want := []int{0, 50, 100, 100}; !reflect.DeepEqual(out.Data, want) {
		t.Errorf("got %v, want %v", out.Data, want)
	}
	if out.SourceBitDepth != 16 {
		t.Errorf("SourceBitDepth = %d, want 16", out.SourceBitDepth)
	}

	// Rounding half away from zero, including negative samples.
	roundEnv, err := NewGainEnvelope(GainLinear, []GainPoint{
		{Frame: 0, Value: 0.5},
		{Frame: 4, Value: 0.5},
	})
	if err != nil {
		t.Fatalf("NewGainEnvelope returned an unexpected error: %v", err)
	}
	roundBuf := &IntBuffer{
		Format:         FormatMono44100,
		SourceBitDepth: 16,
		Data:           []int{1, -1, 3, -3},
	}
	roundOut, err := roundBuf.ApplyGain(roundEnv, 0)
	if err != nil {
		t.Fatalf("ApplyGain returned an unexpected error: %v", err)
	}
	// 0.5 -> 1, -0.5 -> -1, 1.5 -> 2, -1.5 -> -2
	if want := []int{1, -1, 2, -2}; !reflect.DeepEqual(roundOut.Data, want) {
		t.Errorf("rounding got %v, want %v", roundOut.Data, want)
	}

	// Clipping: a gain of 2 on 16 bit full scale samples must saturate.
	boostEnv, err := NewGainEnvelope(GainLinear, []GainPoint{{Frame: 0, Value: 2}})
	if err != nil {
		t.Fatalf("NewGainEnvelope returned an unexpected error: %v", err)
	}
	clipBuf := &IntBuffer{
		Format:         FormatMono44100,
		SourceBitDepth: 16,
		Data:           []int{32767, -32768, 10},
	}
	clipOut, err := clipBuf.ApplyGain(boostEnv, 0)
	if err != nil {
		t.Fatalf("ApplyGain returned an unexpected error: %v", err)
	}
	if want := []int{32767, -32768, 20}; !reflect.DeepEqual(clipOut.Data, want) {
		t.Errorf("clipping got %v, want %v", clipOut.Data, want)
	}

	// 8 bit clipping uses the 8 bit signed range.
	clip8Buf := &IntBuffer{
		Format:         FormatMono44100,
		SourceBitDepth: 8,
		Data:           []int{127},
	}
	clip8Out, err := clip8Buf.ApplyGain(boostEnv, 0)
	if err != nil {
		t.Fatalf("ApplyGain returned an unexpected error: %v", err)
	}
	if want := []int{127}; !reflect.DeepEqual(clip8Out.Data, want) {
		t.Errorf("8bit clipping got %v, want %v", clip8Out.Data, want)
	}
}

// Integer chunk processing must be identical to whole buffer processing.
func TestIntBuffer_ApplyGain_chunkConsistency(t *testing.T) {
	envelope, err := NewGainEnvelope(GainLinear, []GainPoint{
		{Frame: 0, Value: 0},
		{Frame: 3, Value: 1}, // control point on the 3-frame chunk boundary
		{Frame: 6, Value: 0.3},
	})
	if err != nil {
		t.Fatalf("NewGainEnvelope returned an unexpected error: %v", err)
	}
	data := []int{1000, 1000, 1000, 1000, 1000, 1000, 1000}
	whole := &IntBuffer{Format: FormatMono44100, SourceBitDepth: 16, Data: data}
	wholeOut, err := whole.ApplyGain(envelope, 0)
	if err != nil {
		t.Fatalf("whole ApplyGain returned an unexpected error: %v", err)
	}

	const chunkSize = 3
	stitched := make([]int, 0, len(data))
	for start := 0; start < len(data); start += chunkSize {
		end := start + chunkSize
		if end > len(data) {
			end = len(data)
		}
		chunk := &IntBuffer{
			Format:         FormatMono44100,
			SourceBitDepth: 16,
			Data:           append([]int(nil), data[start:end]...),
		}
		out, err := chunk.ApplyGain(envelope, start)
		if err != nil {
			t.Fatalf("chunk ApplyGain returned an unexpected error: %v", err)
		}
		stitched = append(stitched, out.Data...)
	}
	if !reflect.DeepEqual(stitched, wholeOut.Data) {
		t.Errorf("stitched %v, want whole %v", stitched, wholeOut.Data)
	}
}

// Float32 buffers follow the same timeline as float64 buffers.
func TestFloat32Buffer_ApplyGain(t *testing.T) {
	envelope, err := NewGainEnvelope(GainLinear, []GainPoint{
		{Frame: 0, Value: 0},
		{Frame: 2, Value: 1},
	})
	if err != nil {
		t.Fatalf("NewGainEnvelope returned an unexpected error: %v", err)
	}
	buf := &Float32Buffer{
		Format:         FormatMono44100,
		SourceBitDepth: 16,
		Data:           []float32{1, 1, 1, 1},
	}
	out, err := buf.ApplyGain(envelope, 0)
	if err != nil {
		t.Fatalf("ApplyGain returned an unexpected error: %v", err)
	}
	if out.SourceBitDepth != 16 {
		t.Errorf("SourceBitDepth = %d, want 16", out.SourceBitDepth)
	}
	float32SlicesAlmostEqual(t, out.Data, []float32{0, 0.5, 1, 1}, 1e-7)
}

// The source buffer must not be modified and the output must be independent.
func TestApplyGain_doesNotMutateSource(t *testing.T) {
	envelope, err := NewGainEnvelope(GainLinear, []GainPoint{{Frame: 0, Value: 0.5}})
	if err != nil {
		t.Fatalf("NewGainEnvelope returned an unexpected error: %v", err)
	}
	fBuf := &FloatBuffer{Format: FormatMono44100, Data: []float64{1, 2, 3}}
	fOriginal := append([]float64(nil), fBuf.Data...)
	fOut, err := fBuf.ApplyGain(envelope, 0)
	if err != nil {
		t.Fatalf("ApplyGain returned an unexpected error: %v", err)
	}
	if !float64SlicesEqual(fBuf.Data, fOriginal) {
		t.Errorf("float source mutated: %v", fBuf.Data)
	}
	fOut.Data[0] = 999
	if fBuf.Data[0] == 999 {
		t.Error("output shares its backing array with the float source")
	}

	iBuf := &IntBuffer{Format: FormatMono44100, SourceBitDepth: 16, Data: []int{1, 2, 3}}
	iOriginal := append([]int(nil), iBuf.Data...)
	iOut, err := iBuf.ApplyGain(envelope, 0)
	if err != nil {
		t.Fatalf("ApplyGain returned an unexpected error: %v", err)
	}
	if !reflect.DeepEqual(iBuf.Data, iOriginal) {
		t.Errorf("int source mutated: %v", iBuf.Data)
	}
	iOut.Data[0] = 999
	if iBuf.Data[0] == 999 {
		t.Error("output shares its backing array with the int source")
	}
}

// A nil envelope behaves as a constant unity gain.
func TestApplyGain_nilEnvelopeIsUnity(t *testing.T) {
	buf := &FloatBuffer{Format: FormatMono44100, Data: []float64{0.5, -1, 2}}
	out, err := buf.ApplyGain(nil, 0)
	if err != nil {
		t.Fatalf("ApplyGain returned an unexpected error: %v", err)
	}
	if want := []float64{0.5, -1, 2}; !float64SlicesEqual(out.Data, want) {
		t.Errorf("got %v, want %v", out.Data, want)
	}
	if got := (*GainEnvelope)(nil).ValueAt(42); got != 1 {
		t.Errorf("nil envelope ValueAt = %v, want 1", got)
	}
}

// When the source bit depth is unknown it is inferred from the data, matching
// the conversion helpers used elsewhere in the package.
func TestIntBuffer_ApplyGain_infersBitDepth(t *testing.T) {
	unity, err := NewGainEnvelope(GainLinear, []GainPoint{{Frame: 0, Value: 1}})
	if err != nil {
		t.Fatalf("NewGainEnvelope returned an unexpected error: %v", err)
	}
	boost, err := NewGainEnvelope(GainLinear, []GainPoint{{Frame: 0, Value: 10}})
	if err != nil {
		t.Fatalf("NewGainEnvelope returned an unexpected error: %v", err)
	}

	cases := []struct {
		name           string
		data           []int
		wantBitDepth   int
		wantClippedMax int
	}{
		{name: "8bit", data: []int{100}, wantBitDepth: 8, wantClippedMax: 127},
		{name: "16bit", data: []int{30000}, wantBitDepth: 16, wantClippedMax: 32767},
		{name: "24bit", data: []int{8000000}, wantBitDepth: 24, wantClippedMax: 8388607},
		{name: "32bit", data: []int{300000000}, wantBitDepth: 32, wantClippedMax: 2147483647},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			buf := &IntBuffer{Format: FormatMono44100, Data: tc.data}
			out, err := buf.ApplyGain(unity, 0)
			if err != nil {
				t.Fatalf("ApplyGain returned an unexpected error: %v", err)
			}
			if out.SourceBitDepth != tc.wantBitDepth {
				t.Errorf("inferred bit depth = %d, want %d", out.SourceBitDepth, tc.wantBitDepth)
			}

			boosted, err := buf.ApplyGain(boost, 0)
			if err != nil {
				t.Fatalf("boost ApplyGain returned an unexpected error: %v", err)
			}
			if boosted.Data[0] != tc.wantClippedMax {
				t.Errorf("clipped %d to %d, want %d", tc.data[0], boosted.Data[0], tc.wantClippedMax)
			}
		})
	}
}

// A missing format defaults to mono and all buffer types reject invalid calls.
func TestApplyGain_formatAndErrorPaths(t *testing.T) {
	envelope, err := NewGainEnvelope(GainLinear, []GainPoint{{Frame: 0, Value: 0.5}})
	if err != nil {
		t.Fatalf("NewGainEnvelope returned an unexpected error: %v", err)
	}

	// Nil format: treated as a single channel.
	mono := &FloatBuffer{Data: []float64{2, 4}}
	out, err := mono.ApplyGain(envelope, 0)
	if err != nil {
		t.Fatalf("ApplyGain returned an unexpected error: %v", err)
	}
	if want := []float64{1, 2}; !float64SlicesEqual(out.Data, want) {
		t.Errorf("nil format got %v, want %v", out.Data, want)
	}
	if out.Format != nil {
		t.Error("the output format should be nil when the input format is nil")
	}

	f32 := &Float32Buffer{Data: []float32{1}}
	if _, err := f32.ApplyGain(envelope, -2); err != ErrNegativeFrameOffset {
		t.Errorf("float32 negative offset got %v, want %v", err, ErrNegativeFrameOffset)
	}
	var nilF32 *Float32Buffer
	if _, err := nilF32.ApplyGain(envelope, 0); err != ErrInvalidBuffer {
		t.Errorf("nil float32 buffer got %v, want %v", err, ErrInvalidBuffer)
	}

	intBuf := &IntBuffer{SourceBitDepth: 16, Data: []int{1}}
	if _, err := intBuf.ApplyGain(envelope, -1); err != ErrNegativeFrameOffset {
		t.Errorf("int negative offset got %v, want %v", err, ErrNegativeFrameOffset)
	}
	var nilInt *IntBuffer
	if _, err := nilInt.ApplyGain(envelope, 0); err != ErrInvalidBuffer {
		t.Errorf("nil int buffer got %v, want %v", err, ErrInvalidBuffer)
	}
}

// A single control point applies a constant gain across the whole stream.
func TestGainEnvelope_singlePoint(t *testing.T) {
	envelope, err := NewGainEnvelope(GainLinear, []GainPoint{{Frame: 3, Value: 0.7}})
	if err != nil {
		t.Fatalf("NewGainEnvelope returned an unexpected error: %v", err)
	}
	for _, frame := range []int{0, 2, 3, 9} {
		if got := envelope.ValueAt(frame); got != 0.7 {
			t.Errorf("ValueAt(%d) = %v, want 0.7", frame, got)
		}
	}
}

// All invalid envelope definitions and applications have deterministic errors.
func TestNewGainEnvelope_errors(t *testing.T) {
	cases := []struct {
		name   string
		unit   GainUnit
		points []GainPoint
		want   error
	}{
		{name: "unknown unit", unit: GainUnit(42), points: []GainPoint{{Frame: 0, Value: 1}}, want: ErrInvalidGainUnit},
		{name: "no points", unit: GainLinear, points: nil, want: ErrNoGainPoints},
		{name: "negative frame", unit: GainLinear, points: []GainPoint{{Frame: -1, Value: 1}}, want: ErrNegativeGainFrame},
		{name: "duplicate frame", unit: GainLinear, points: []GainPoint{
			{Frame: 2, Value: 1}, {Frame: 2, Value: 0.5},
		}, want: ErrDuplicateGainFrame},
		{name: "NaN linear gain", unit: GainLinear, points: []GainPoint{{Frame: 0, Value: math.NaN()}}, want: ErrInvalidGainValue},
		{name: "+Inf linear gain", unit: GainLinear, points: []GainPoint{{Frame: 0, Value: math.Inf(1)}}, want: ErrInvalidGainValue},
		{name: "-Inf decibel gain", unit: GainDecibel, points: []GainPoint{{Frame: 0, Value: math.Inf(-1)}}, want: ErrInvalidGainValue},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := NewGainEnvelope(tc.unit, tc.points); err != tc.want {
				t.Errorf("got error %v, want %v", err, tc.want)
			}
		})
	}

	// Negative frame offsets are rejected at application time.
	envelope, err := NewGainEnvelope(GainLinear, []GainPoint{{Frame: 0, Value: 1}})
	if err != nil {
		t.Fatalf("NewGainEnvelope returned an unexpected error: %v", err)
	}
	buf := &FloatBuffer{Format: FormatMono44100, Data: []float64{1}}
	if _, err := buf.ApplyGain(envelope, -1); err != ErrNegativeFrameOffset {
		t.Errorf("negative offset got error %v, want %v", err, ErrNegativeFrameOffset)
	}
	var nilBuf *FloatBuffer
	if _, err := nilBuf.ApplyGain(envelope, 0); err != ErrInvalidBuffer {
		t.Errorf("nil buffer got error %v, want %v", err, ErrInvalidBuffer)
	}
}

// Control points provided out of order are stored sorted and the caller's
// slice is left untouched.
func TestNewGainEnvelope_sortsPoints(t *testing.T) {
	input := []GainPoint{
		{Frame: 4, Value: 0.4},
		{Frame: 0, Value: 1},
		{Frame: 2, Value: 0},
	}
	envelope, err := NewGainEnvelope(GainLinear, input)
	if err != nil {
		t.Fatalf("NewGainEnvelope returned an unexpected error: %v", err)
	}
	wantFrames := []int{0, 2, 4}
	points := envelope.Points()
	for i, point := range points {
		if point.Frame != wantFrames[i] {
			t.Errorf("point %d frame = %d, want %d", i, point.Frame, wantFrames[i])
		}
	}
	// Mutating the returned copy must not affect the envelope.
	points[0].Value = 1234
	if envelope.Points()[0].Value != 1 {
		t.Error("Points() returned the envelope's internal slice")
	}
	// The caller input keeps its original order.
	if input[0].Frame != 4 {
		t.Errorf("input slice was reordered: %v", input)
	}
	if envelope.Unit() != GainLinear {
		t.Errorf("Unit() = %v, want GainLinear", envelope.Unit())
	}
}
