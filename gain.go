package audio

import (
	"errors"
	"math"
	"sort"
)

// GainUnit describes how the Value field of a GainPoint must be interpreted.
type GainUnit uint8

const (
	// GainLinear means a GainPoint Value is a linear gain multiplier
	// (1 means unity, 0.5 attenuates by 6dB, 2 boosts by 6dB).
	GainLinear GainUnit = iota
	// GainDecibel means a GainPoint Value is expressed in decibels.
	// Values are converted to linear multipliers with 10^(dB/20).
	GainDecibel
)

var (
	// ErrInvalidGainUnit is returned when a gain envelope is built with a
	// gain unit that is neither GainLinear nor GainDecibel.
	ErrInvalidGainUnit = errors.New("invalid gain unit")
	// ErrNoGainPoints is returned when a gain envelope is built without any
	// control points.
	ErrNoGainPoints = errors.New("a gain envelope requires at least one gain point")
	// ErrNegativeGainFrame is returned when a control point is located at a
	// negative sample frame. Sample frames are 0 based.
	ErrNegativeGainFrame = errors.New("gain points cannot be located at a negative frame")
	// ErrDuplicateGainFrame is returned when two control points share the
	// same sample frame: a single frame can only carry a single gain value.
	ErrDuplicateGainFrame = errors.New("two gain points cannot share the same frame")
	// ErrInvalidGainValue is returned when a control point carries a
	// non-finite gain value (NaN, +Inf or -Inf).
	ErrInvalidGainValue = errors.New("gain point values must be finite")
	// ErrNegativeFrameOffset is returned when an envelope is applied to a
	// chunk with a negative frame offset.
	ErrNegativeFrameOffset = errors.New("the frame offset cannot be negative")
)

// GainPoint is a single gain control point located at a sample frame.
// All channels of a buffer share the same gain timeline, therefore a point
// applies to every channel at that frame.
type GainPoint struct {
	// Frame is the position of the control point expressed in sample frames.
	// Frame values are 0 based and must not be negative.
	Frame int
	// Value is the gain at Frame. It is interpreted as a linear multiplier
	// or as decibels depending on the GainUnit used to build the envelope.
	Value float64
}

// GainEnvelope defines a per-frame gain curve driven by gain control points.
// The gain is linearly interpolated between two consecutive control points
// (in the linear gain domain, even for decibel points which are converted to
// linear values when the envelope is built).
//
// A GainEnvelope is a pure, read-only value once built: applying it only reads
// the envelope. Applying the same envelope to a whole buffer is therefore
// sample-identical to applying it to any partition of that buffer, provided
// each chunk is processed with its absolute starting frame passed as offset.
// A control point falling exactly on a chunk boundary is neither duplicated
// nor skipped because the boundary frame belongs to a single chunk.
type GainEnvelope struct {
	// unit is the interpretation of the control point values provided by
	// the caller.
	unit GainUnit
	// points are the control points sorted by frame.
	points []GainPoint
	// linear holds the linear gain multiplier corresponding to each point,
	// aligned by index with points.
	linear []float64
}

// NewGainEnvelope builds a GainEnvelope from the provided control points.
// The points do not need to be sorted: a copy is made and sorted by frame.
// It returns an error when the points are empty, use an unknown gain unit,
// reference a negative or duplicated frame, or carry a non-finite gain value.
func NewGainEnvelope(unit GainUnit, points []GainPoint) (*GainEnvelope, error) {
	if unit != GainLinear && unit != GainDecibel {
		return nil, ErrInvalidGainUnit
	}
	if len(points) == 0 {
		return nil, ErrNoGainPoints
	}

	envelope := &GainEnvelope{
		unit:   unit,
		points: make([]GainPoint, len(points)),
		linear: make([]float64, len(points)),
	}
	copy(envelope.points, points)
	sort.Sort(gainPointsByFrame(envelope.points))

	for i, point := range envelope.points {
		if point.Frame < 0 {
			return nil, ErrNegativeGainFrame
		}
		if i > 0 && point.Frame == envelope.points[i-1].Frame {
			return nil, ErrDuplicateGainFrame
		}
		if math.IsNaN(point.Value) || math.IsInf(point.Value, 0) {
			return nil, ErrInvalidGainValue
		}
		if unit == GainDecibel {
			envelope.linear[i] = math.Pow(10, point.Value/20)
		} else {
			envelope.linear[i] = point.Value
		}
	}

	return envelope, nil
}

// gainPointsByFrame sorts gain control points by frame.
type gainPointsByFrame []GainPoint

func (g gainPointsByFrame) Len() int           { return len(g) }
func (g gainPointsByFrame) Less(i, j int) bool { return g[i].Frame < g[j].Frame }
func (g gainPointsByFrame) Swap(i, j int)      { g[i], g[j] = g[j], g[i] }

// Unit returns the interpretation (linear or decibel) of the control point
// values used to build the envelope.
func (e *GainEnvelope) Unit() GainUnit {
	if e == nil {
		return GainLinear
	}
	return e.unit
}

// Points returns a copy of the envelope control points sorted by frame.
func (e *GainEnvelope) Points() []GainPoint {
	if e == nil {
		return nil
	}
	out := make([]GainPoint, len(e.points))
	copy(out, e.points)
	return out
}

// ValueAt returns the linear gain multiplier to apply at the absolute sample
// frame frame.
//
// Before the first control point the gain stays equal to the first point
// value, and after the last control point it stays equal to the last point
// value (the ends of the buffer simply hold the nearest end value). Between
// two points the gain is linearly interpolated in the linear domain. A frame
// matching a control point exactly returns that point value, which guarantees
// chunk boundaries are sample identical regardless of how the buffer is split.
// A nil envelope behaves as a constant unity (1.0) gain.
func (e *GainEnvelope) ValueAt(frame int) float64 {
	if e == nil || len(e.points) == 0 {
		return 1
	}
	last := len(e.points) - 1
	if frame <= e.points[0].Frame {
		return e.linear[0]
	}
	if frame >= e.points[last].Frame {
		return e.linear[last]
	}

	// j is the first point whose frame is strictly greater than frame,
	// so the gain at frame is interpolated between points[j-1] and points[j].
	j := sort.Search(len(e.points), func(i int) bool {
		return e.points[i].Frame > frame
	})
	i := j - 1
	span := float64(e.points[j].Frame - e.points[i].Frame)
	position := float64(frame-e.points[i].Frame) / span
	return e.linear[i] + position*(e.linear[j]-e.linear[i])
}

// ApplyGain returns a new FloatBuffer containing the samples of buf scaled by
// the envelope gain. The source buffer is never modified.
//
// frameOffset is the absolute frame of the first frame of buf within the full
// stream. Pass 0 when processing a whole buffer from its start; pass the
// number of frames already processed when applying the envelope chunk by
// chunk. Every channel of a frame shares the same interpolated gain.
func (buf *FloatBuffer) ApplyGain(envelope *GainEnvelope, frameOffset int) (*FloatBuffer, error) {
	if buf == nil {
		return nil, ErrInvalidBuffer
	}
	if frameOffset < 0 {
		return nil, ErrNegativeFrameOffset
	}
	numChannels := numGainChannels(buf.Format)
	numFrames := len(buf.Data) / numChannels

	out := &FloatBuffer{
		Data:   make([]float64, len(buf.Data)),
		Format: cloneGainFormat(buf.Format),
	}
	for frame := 0; frame < numFrames; frame++ {
		gain := envelope.ValueAt(frameOffset + frame)
		base := frame * numChannels
		for channel := 0; channel < numChannels; channel++ {
			out.Data[base+channel] = buf.Data[base+channel] * gain
		}
	}
	return out, nil
}

// ApplyGain returns a new Float32Buffer containing the samples of buf scaled
// by the envelope gain. The interpolation is computed in float64 before the
// result is stored as float32. The source buffer is never modified.
//
// frameOffset has the same meaning as for FloatBuffer.ApplyGain.
func (buf *Float32Buffer) ApplyGain(envelope *GainEnvelope, frameOffset int) (*Float32Buffer, error) {
	if buf == nil {
		return nil, ErrInvalidBuffer
	}
	if frameOffset < 0 {
		return nil, ErrNegativeFrameOffset
	}
	numChannels := numGainChannels(buf.Format)
	numFrames := len(buf.Data) / numChannels

	out := &Float32Buffer{
		Data:           make([]float32, len(buf.Data)),
		Format:         cloneGainFormat(buf.Format),
		SourceBitDepth: buf.SourceBitDepth,
	}
	for frame := 0; frame < numFrames; frame++ {
		gain := envelope.ValueAt(frameOffset + frame)
		base := frame * numChannels
		for channel := 0; channel < numChannels; channel++ {
			out.Data[base+channel] = float32(float64(buf.Data[base+channel]) * gain)
		}
	}
	return out, nil
}

// ApplyGain returns a new IntBuffer containing the samples of buf scaled by
// the envelope gain. The source buffer is never modified.
//
// Each sample is converted to float64, scaled by the interpolated gain,
// rounded half away from zero and clipped to the signed integer range
// inferred from buf.SourceBitDepth so an amplified signal cannot overflow the
// destination type. The returned buffer carries the effective source bit
// depth (8, 16, 24, 32 or 64).
//
// frameOffset has the same meaning as for FloatBuffer.ApplyGain.
func (buf *IntBuffer) ApplyGain(envelope *GainEnvelope, frameOffset int) (*IntBuffer, error) {
	if buf == nil {
		return nil, ErrInvalidBuffer
	}
	if frameOffset < 0 {
		return nil, ErrNegativeFrameOffset
	}
	numChannels := numGainChannels(buf.Format)
	numFrames := len(buf.Data) / numChannels
	bitDepth := effectiveIntBitDepth(buf)
	min, max := signedIntRange(bitDepth)

	out := &IntBuffer{
		Data:           make([]int, len(buf.Data)),
		Format:         cloneGainFormat(buf.Format),
		SourceBitDepth: bitDepth,
	}
	for frame := 0; frame < numFrames; frame++ {
		gain := envelope.ValueAt(frameOffset + frame)
		base := frame * numChannels
		for channel := 0; channel < numChannels; channel++ {
			scaled := float64(buf.Data[base+channel]) * gain
			out.Data[base+channel] = clipToSignedInt(roundHalfAwayFromZero(scaled), min, max)
		}
	}
	return out, nil
}

// numGainChannels returns the channel count of a format, defaulting to mono
// when the format is missing or declares no channel.
func numGainChannels(format *Format) int {
	if format == nil || format.NumChannels <= 0 {
		return 1
	}
	return format.NumChannels
}

// cloneGainFormat returns a detached copy of a format so the output buffer
// does not share the receiver's format pointer.
func cloneGainFormat(format *Format) *Format {
	if format == nil {
		return nil
	}
	return &Format{
		NumChannels: format.NumChannels,
		SampleRate:  format.SampleRate,
	}
}

// effectiveIntBitDepth resolves the bit depth used to clip the output of an
// integer gain application. An explicit SourceBitDepth is honored when it is a
// supported signed integer width, otherwise the depth is inferred from the
// largest absolute sample, mirroring the heuristic used by the conversions
// between integer and float buffers.
func effectiveIntBitDepth(buf *IntBuffer) int {
	switch buf.SourceBitDepth {
	case 8, 16, 24, 32, 64:
		return buf.SourceBitDepth
	}
	var max int64
	for _, sample := range buf.Data {
		value := int64(sample)
		if value < 0 {
			value = -value
		}
		if value > max {
			max = value
		}
	}
	bitDepth := 8
	if max > 127 {
		bitDepth = 16
	}
	if max > 32767 {
		bitDepth = 24
	}
	if max > 8388607 {
		bitDepth = 32
	}
	if max > 2147483647 {
		bitDepth = 64
	}
	return bitDepth
}

// signedIntRange returns the inclusive minimum and maximum value of a signed
// integer stored on bitDepth bits. The 64 bit bounds are derived from
// bitwise operations rather than a float conversion so they stay exact on
// both 32 and 64 bit builds.
func signedIntRange(bitDepth int) (min, max int) {
	if bitDepth >= 64 {
		// On a 64 bit build these are the native int bounds; on a 32 bit
		// build they saturate to the 32 bit signed range, which is the
		// widest range an int can hold there.
		max64 := int64(^uint64(0) >> 1)
		min64 := -max64 - 1
		if ^uint(0)>>63 == 0 {
			return int(min64 >> 32), int(max64 >> 32)
		}
		return int(min64), int(max64)
	}
	limit := int(math.Pow(2, float64(bitDepth)-1))
	return -limit, limit - 1
}

// roundHalfAwayFromZero rounds v to the nearest integer, rounding halves away
// from zero (e.g. 0.5 -> 1 and -0.5 -> -1). NaN is mapped to 0.
func roundHalfAwayFromZero(v float64) int {
	if math.IsNaN(v) {
		return 0
	}
	if v >= 0 {
		return int(math.Floor(v + 0.5))
	}
	return int(math.Ceil(v - 0.5))
}

// clipToSignedInt clamps value to the inclusive [min, max] signed integer
// range.
func clipToSignedInt(value, min, max int) int {
	if value < min {
		return min
	}
	if value > max {
		return max
	}
	return value
}
